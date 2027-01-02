"""Offline contract tests for split torch-aurora / aurora-training packaging."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

try:
    import tomllib
except ImportError:
    import tomli as tomllib
from pathlib import Path
try:
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name as norm
    from packaging.version import Version
except ImportError:
    from setuptools._vendor.packaging.requirements import Requirement
    from setuptools._vendor.packaging.utils import canonicalize_name as norm
    from setuptools._vendor.packaging.version import Version

REPO = Path(__file__).resolve().parents[2]
WHEEL_SCRIPT = REPO / "packaging" / "build-torch-aurora-wheel.sh"
HF_DEPS = {"transformers", "peft", "safetensors"}


def _heredoc(text: str, marker: str) -> str:
    return text[text.index(marker):].split("\n", 1)[1].split("\nPYEOF\n", 1)[0] + "\n"


def _build_wheels(out_dir: Path) -> tuple[Path, Path]:
    from setuptools import build_meta

    setup_py = _heredoc(WHEEL_SCRIPT.read_text(), 'cat > "${STAGE_DIR}/setup.py" <<\'PYEOF\'')
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        b_dir, t_dir = stage / "b", stage / "t"
        (b_dir / "torch_aurora").mkdir(parents=True)
        shutil.copy2(REPO / "torch_aurora" / "pyproject.toml", b_dir / "pyproject.toml")
        for p in (REPO / "torch_aurora" / "torch_aurora").glob("*.py"):
            shutil.copy2(p, b_dir / "torch_aurora" / p.name)
        (b_dir / "torch_aurora" / "_C.cpython-test.so").write_bytes(b"")
        (b_dir / "setup.py").write_text(setup_py)
        (t_dir / "aurora_training").mkdir(parents=True)
        for f in ("pyproject.toml", "README.md"):
            shutil.copy2(REPO / "training" / f, t_dir / f)
        for p in (REPO / "training" / "aurora_training").glob("*.py"):
            shutil.copy2(p, t_dir / "aurora_training" / p.name)
        cwd = os.getcwd()
        try:
            os.chdir(b_dir)
            b_whl = build_meta.build_wheel(str(out_dir))
            os.chdir(t_dir)
            t_whl = build_meta.build_wheel(str(out_dir))
        finally:
            os.chdir(cwd)
    return out_dir / b_whl, out_dir / t_whl


class SplitPackagingTests(unittest.TestCase):
    def test_pyproject_metadata_contract(self):
        b = tomllib.loads((REPO / "torch_aurora" / "pyproject.toml").read_text())["project"]
        t = tomllib.loads((REPO / "training" / "pyproject.toml").read_text())["project"]
        b_base = {norm(Requirement(r).name): Requirement(r) for r in b["dependencies"]}
        b_hf = {norm(Requirement(r).name): Requirement(r) for r in b["optional-dependencies"]["hf"]}
        t_base = {norm(Requirement(r).name): Requirement(r) for r in t["dependencies"]}
        t_hf = {norm(Requirement(r).name) for r in t["optional-dependencies"]["hf"]}

        self.assertIn("torch", b_base)
        self.assertFalse(set(b_base) & ({"aurora-training"} | HF_DEPS))
        self.assertFalse(set(b_hf) & HF_DEPS)
        self.assertIn("hf", {norm(e) for e in b_hf["aurora-training"].extras})
        self.assertTrue(b_hf["aurora-training"].specifier.contains(Version(t["version"])))
        self.assertIn("torch", t_base)
        self.assertFalse(set(t_base) & HF_DEPS)
        self.assertTrue(HF_DEPS <= t_hf)
        self.assertTrue(t_base["torch-aurora"].specifier.contains(Version(b["version"])))
        self.assertFalse(t_base["torch-aurora"].specifier.contains(Version("0.1.0")))
        self.assertEqual(b["entry-points"]["torch.backends"]["aurora"], "torch_aurora:_autoload")
        self.assertNotIn("torch.backends", t.get("entry-points", {}))
        self.assertEqual(t["entry-points"]["torch_aurora.extensions.v1"]["training"], "aurora_training")

    def test_wheel_boundary_verifier(self):
        verifier = REPO / "packaging" / "check_wheels.py"

        def run(directory, only=False):
            return subprocess.run(
                [sys.executable, "-I", str(verifier), str(directory), "1" if only else "0"],
                text=True, capture_output=True,
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dist = root / "dist"
            dist.mkdir()
            backend, training = _build_wheels(dist)
            check = run(dist)
            self.assertEqual(check.returncode, 0, check.stderr)
            self.assertNotEqual(run(dist, True).returncode, 0)
            only = root / "only"
            only.mkdir()
            shutil.copy2(backend, only)
            self.assertEqual(run(only, True).returncode, 0)

            for wheel, suffix, data in [
                (backend, "torch_aurora/hf_patch.py", b""),
                (backend, "/METADATA", b'Requires-Dist: transformers>=4.50; extra == "hf"\n'),
                (training, "/entry_points.txt", b"\n[torch.backends]\naurora = aurora_training:_bad\n"),
                (training, "aurora_training/_C.so", b""),
            ]:
                with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as tmp_bad:
                    bad = Path(tmp_bad)
                    shutil.copy2(training if wheel == backend else backend, bad)
                    with zipfile.ZipFile(wheel) as src, zipfile.ZipFile(bad / wheel.name, "w") as dst:
                        for name in src.namelist():
                            dst.writestr(name, src.read(name) + (data if name.endswith(suffix) else b""))
                        if not suffix.startswith("/"):
                            dst.writestr(suffix, data)
                    self.assertNotEqual(run(bad).returncode, 0)
