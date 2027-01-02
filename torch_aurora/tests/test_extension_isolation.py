"""Focused isolation, startup, and alias-scoping tests for torch_aurora extensions."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import types
import warnings

import pytest

EXTENSIONS_PATH = Path(__file__).resolve().parents[1] / "torch_aurora" / "_extensions.py"


def _write_dist_info(site_dir: Path, dist_name: str, version: str, entry_points: str) -> None:
    dist_dir = site_dir / f"{dist_name.replace('-', '_')}-{version}.dist-info"
    dist_dir.mkdir(parents=True, exist_ok=True)
    (dist_dir / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {dist_name}\nVersion: {version}\n", encoding="utf-8")
    (dist_dir / "entry_points.txt").write_text(entry_points, encoding="utf-8")


def _require_real_torch_aurora():
    pytest.importorskip("torch")
    return pytest.importorskip("torch_aurora")


def _base_env(extra_paths: list[Path] | None = None, **overrides: str) -> dict[str, str]:
    has_ep = any(ep.value == "torch_aurora:_autoload" for ep in importlib.metadata.entry_points(group="torch.backends"))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([*(str(p) for p in (extra_paths or ())), *sys.path]), TORCH_DEVICE_BACKEND_AUTOLOAD="1" if has_ep else "0", TORCH_AURORA_AUTO_TRAINING="1")
    env.update(overrides)
    return env


def test_registry_offline_isolation_and_scoping():
    """Offline check of ExtensionRegistry failure isolation, rollback, and allowlists."""
    spec = importlib.util.spec_from_file_location("_test_aurora_ext", EXTENSIONS_PATH)
    ext = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ext
    spec.loader.exec_module(ext)

    backend = types.ModuleType("fake_ta")
    backend.is_available = lambda: True
    reg, good_ran = ext.ExtensionRegistry(backend), []

    class _EP:
        def __init__(self, name, value, loader):
            self.name, self.value, self._loader = name, value, loader
            self.dist = types.SimpleNamespace(name=f"dist-{name}")

        module = property(lambda self: importlib.metadata.EntryPoint(self.name, self.value, ext.EXTENSION_ENTRY_POINT_GROUP).module)
        attr = property(lambda self: importlib.metadata.EntryPoint(self.name, self.value, ext.EXTENSION_ENTRY_POINT_GROUP).attr)
        load = lambda self: self._loader()

    def _partial_crash():
        pkg = types.ModuleType("partial_pkg"); pkg.patch_hf = lambda: "partial"
        reg.register_training_api(pkg, exports=("patch_hf",))
        raise RuntimeError("boom after register")

    def _rogue():
        pkg = types.ModuleType("rogue_pkg"); pkg.__all__ = ["is_available"]
        reg.register_training_api(pkg)

    def _good():
        pkg = types.ModuleType("good_pkg"); pkg.patch_hf = lambda: "good"
        reg.register_training_api(pkg, exports=("patch_hf",))
        good_ran.append("ok")
        return pkg

    entries = [
        _EP("malformed", ":bad", lambda: None), _EP("dots", "a..b", lambda: None),
        _EP("self_ref", "fake_ta", lambda: None), _EP("rogue", "rogue_pkg", _rogue),
        _EP("partial", "partial_pkg", _partial_crash), _EP("good", "good_pkg", _good),
        _EP("good", "good_pkg", _good),
        _EP("conflict", "other_pkg", lambda: reg.register_training_api(types.ModuleType("other_pkg"), exports=("patch_hf",))),
    ]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loaded = reg.load_extensions(entries=entries)

    found, patch_fn = reg.resolve_attr("patch_hf")
    assert loaded == ("good",) and good_ran == ["ok"] and backend.is_available() is True and found and patch_fn() == "good"
    err_map = {e.name: e.error_type for e in reg.load_errors}
    assert set(err_map) == {"malformed", "dots", "self_ref", "rogue", "partial", "conflict"}
    assert err_map["rogue"] == "ValueError" and err_map["conflict"] == "RuntimeError" and len(caught) == 6
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        reg.load_extensions(entries=[_EP("late_bad", "late_pkg", lambda: (_ for _ in ()).throw(RuntimeError("x")))])
    assert any(e.name == "late_bad" for e in reg.load_errors)


@pytest.mark.parametrize("warning_flags", [(), ("-W", "error")])
def test_malformed_and_failing_plugins_isolated_on_torch_import(tmp_path, warning_flags):
    """Real `import torch` survives malformed/crashing plugins and still loads working extensions."""
    _require_real_torch_aurora()
    has_training = importlib.util.find_spec("aurora_training") is not None

    plugins = tmp_path / "plugins"
    plugins.mkdir()
    (plugins / "bad_crash_plugin.py").write_text("raise RuntimeError('plugin import boom')\n", encoding="utf-8")
    (plugins / "bad_syntax_plugin.py").write_text("def broken( ===\n", encoding="utf-8")
    (plugins / "partial_crash_plugin.py").write_text(
        "import sys, torch_aurora\npatch_hf = lambda *a, **k: 'partial'\n"
        "torch_aurora.register_training_api(sys.modules[__name__], exports=('patch_hf',))\n"
        "raise RuntimeError('boom after register')\n", encoding="utf-8",
    )
    (plugins / "rogue_plugin.py").write_text(
        "import types, torch_aurora\np = types.ModuleType('rogue_pkg'); p.__all__ = ['is_available']\n"
        "torch_aurora.register_training_api(p)\n", encoding="utf-8",
    )
    (plugins / "good_sibling_plugin.py").write_text("ACTIVATED = True\n", encoding="utf-8")
    _write_dist_info(
        plugins, "00-bad-isolation-test", "0.0.1",
        "[torch_aurora.extensions.v1]\n00_empty = \n01_colon = :bad\n02_dots = bad..mod\n"
        "03_self = torch_aurora\n04_missing = no_such_aurora_ext_xyz\n05_crash = bad_crash_plugin\n"
        "06_syntax = bad_syntax_plugin\n07_rogue = rogue_plugin\n08_partial = partial_crash_plugin\n"
        "09_good = good_sibling_plugin\n",
    )

    script = textwrap.dedent(f"""
        import json, sys, warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("error" if sys.warnoptions else "always", RuntimeWarning)
            import torch, torch_aurora as backend
        import good_sibling_plugin
        assert torch.aurora is backend and good_sibling_plugin.ACTIVATED is True
        assert "aurora" in torch._dynamo.backends.registry._BACKENDS
        for mod in ("transformers", "peft", "safetensors", "torch_aurora.profiler", "torch_aurora.gdn", "aurora_training._compile"):
            assert mod not in sys.modules, f"unexpected eager import: {{mod}}"
        if {has_training!r}:
            import aurora_training as training
            assert backend.patch_hf is training.patch_hf
            if hasattr(torch.ops.torch_aurora, "_can_swiglu_down"):
                from torch.optim import adam
                assert hasattr(backend, "_training") and getattr(torch.nn.Module.to, "_aurora_training", False) and getattr(adam.adam, "_aurora_training", False)
        print(json.dumps({{"errors": {{e.name: e.error_type for e in backend.extension_load_errors()}}, "loaded": list(backend.loaded_extensions()), "warnings": len(caught)}}))
    """).lstrip()
    proc = subprocess.run([sys.executable, *warning_flags, "-c", script], env=_base_env([plugins]), text=True, capture_output=True, timeout=120)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    expected_bad = {"00_empty", "01_colon", "02_dots", "03_self", "04_missing", "05_crash", "06_syntax", "07_rogue", "08_partial"}
    assert expected_bad <= set(data["errors"]) and "09_good" in data["loaded"]
    assert (not has_training) or ("training" in data["loaded"])
    assert (data["warnings"] >= len(expected_bad)) if not warning_flags else ("torch_aurora warning:" in proc.stderr)


def test_optout_standalone_and_scoped_alias_api():
    """Real `import torch` honors opt-out, standalone lazy startup, no meta_path hooks, and scoped alias checks."""
    _require_real_torch_aurora()
    has_training = importlib.util.find_spec("aurora_training") is not None

    for mode in (("optout", "standalone") if has_training else ("standalone",)):
        script = textwrap.dedent(f"""
            import os, sys, types
            if {mode == "standalone"!r}:
                sys.modules["aurora_training"] = None
            meta_before = list(sys.meta_path)
            import torch, torch_aurora as backend
            from torch.optim import adam
            assert torch.aurora is backend and sys.meta_path == meta_before
            assert "aurora" in torch._dynamo.backends.registry._BACKENDS
            assert not hasattr(backend, "_training") and not getattr(torch.nn.Module.to, "_aurora_training", False) and not getattr(adam.adam, "_aurora_training", False)
            for mod in ("transformers", "torch_aurora.profiler", "torch_aurora.gdn", "aurora_training._training", "aurora_training._compile"):
                assert mod not in sys.modules, f"unexpected eager import: {{mod}}"
            if {mode == "standalone"!r}:
                assert "torch_aurora.ane" not in sys.modules and "torch_aurora.fp8" not in sys.modules
                pkg = types.ModuleType("custom_pkg"); pkg.patch_hf = lambda: "ok"
                bad_mod = types.ModuleType("custom_pkg.compile")
                bad_ext = types.ModuleType("custom_pkg.ane"); bad_ext.__all__ = ["AneLinear"]
                for kwargs, exc in [(dict(exports=("is_available",)), ValueError), (dict(modules=(bad_mod,)), ValueError), (dict(modules=(os,)), ValueError), (dict(extensions=(bad_ext,)), ValueError), (dict(compiler_init=123), TypeError)]:
                    try:
                        backend.register_training_api(pkg, **kwargs)
                    except exc:
                        pass
                    else:
                        raise AssertionError(f"Expected {{exc}} for {{kwargs}}")
                assert sys.meta_path == meta_before
                backend.register_training_api(pkg, exports=("patch_hf",))
                assert backend.patch_hf() == "ok"
                try:
                    backend.register_training_api(types.ModuleType("other_pkg"), exports=("patch_hf",))
                except RuntimeError:
                    pass
                else:
                    raise AssertionError("Expected RuntimeError for conflicting owner")
            else:
                import aurora_training as training
                assert backend.patch_hf is training.patch_hf
        """).lstrip()
        proc = subprocess.run([sys.executable, "-c", script], env=_base_env(TORCH_AURORA_AUTO_TRAINING="0" if mode == "optout" else "1"), text=True, capture_output=True, timeout=120)
        assert proc.returncode == 0, f"mode={mode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
