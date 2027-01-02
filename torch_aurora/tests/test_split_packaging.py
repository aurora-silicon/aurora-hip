"""Offline contract tests for split torch-aurora / aurora-training packaging."""

import importlib.metadata as md
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import unittest
import zipfile

try:
    import tomllib
except ImportError:
    import tomli as tomllib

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
SETUP_HELPER = REPO / "packaging" / "torch_aurora_setup.py"
VERIFIER = REPO / "packaging" / "check_wheels.py"
CMAKE_FILE = REPO / "torch_aurora" / "CMakeLists.txt"
HF_DEPS = {"transformers", "peft", "safetensors"}


def _build_wheels(out_dir: Path, *, bundle_libs: bool = False) -> tuple[Path, Path]:
    from setuptools import build_meta

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        b_dir, t_dir = stage / "b", stage / "t"
        (b_dir / "torch_aurora").mkdir(parents=True)
        shutil.copy2(REPO / "torch_aurora" / "pyproject.toml", b_dir / "pyproject.toml")
        for p in (REPO / "torch_aurora" / "torch_aurora").glob("*.py"):
            shutil.copy2(p, b_dir / "torch_aurora" / p.name)
        (b_dir / "torch_aurora" / "_C.cpython-test.so").write_bytes(b"")
        if bundle_libs:
            (b_dir / "torch_aurora" / "libaurora_hip.so").write_bytes(b"")
        shutil.copy2(SETUP_HELPER, b_dir / "setup.py")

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
    def test_single_setup_helper_no_heredoc_duplication(self):
        self.assertTrue(SETUP_HELPER.is_file(), f"Missing {SETUP_HELPER}")
        script_text = WHEEL_SCRIPT.read_text()
        self.assertIn("torch_aurora_setup.py", script_text)
        self.assertNotIn('cat > "${STAGE_DIR}/setup.py"', script_text)
        setup_text = SETUP_HELPER.read_text()
        self.assertIn("setuptools.command.bdist_wheel", setup_text)
        self.assertIn("wheel.bdist_wheel", setup_text)
        self.assertIn("self.root_is_pure = False", setup_text)

    def test_pyproject_metadata_contract(self):
        b_doc = tomllib.loads((REPO / "torch_aurora" / "pyproject.toml").read_text())
        t_doc = tomllib.loads((REPO / "training" / "pyproject.toml").read_text())
        b, t = b_doc["project"], t_doc["project"]
        b_base = {norm(Requirement(r).name): Requirement(r) for r in b["dependencies"]}
        b_hf = {norm(Requirement(r).name): Requirement(r) for r in b["optional-dependencies"]["hf"]}
        t_base = {norm(Requirement(r).name): Requirement(r) for r in t["dependencies"]}
        t_hf = {norm(Requirement(r).name) for r in t["optional-dependencies"]["hf"]}

        self.assertEqual(b_doc["build-system"]["build-backend"], "setuptools.build_meta")
        self.assertEqual(t_doc["build-system"]["build-backend"], "setuptools.build_meta")
        self.assertEqual(b["requires-python"], ">=3.10")
        self.assertEqual(t["requires-python"], ">=3.10")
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
        def run(directory: Path, only: bool = False, *extra: str):
            return subprocess.run(
                [sys.executable, "-I", str(VERIFIER), str(directory), "1" if only else "0", *extra],
                text=True,
                capture_output=True,
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dist = root / "dist"
            dist.mkdir()
            backend, training = _build_wheels(dist, bundle_libs=False)
            check = run(dist)
            self.assertEqual(check.returncode, 0, check.stderr)
            self.assertEqual(run(dist, False, "--bundled-libs", "forbid").returncode, 0)
            self.assertNotEqual(run(dist, False, "--bundled-libs", "require").returncode, 0)
            self.assertNotEqual(run(dist, True).returncode, 0)

            only = root / "only"
            only.mkdir()
            shutil.copy2(backend, only)
            self.assertEqual(run(only, True).returncode, 0)
            self.assertEqual(run(only, True, "--bundled-libs", "forbid").returncode, 0)
            self.assertNotEqual(run(only, True, "--bundled-libs", "require").returncode, 0)

            bundled_dist = root / "bundled"
            bundled_dist.mkdir()
            _build_wheels(bundled_dist, bundle_libs=True)
            self.assertEqual(run(bundled_dist, False, "--bundled-libs", "allow").returncode, 0)
            self.assertEqual(run(bundled_dist, False, "--bundled-libs", "require").returncode, 0)
            self.assertNotEqual(run(bundled_dist, False, "--bundled-libs", "forbid").returncode, 0)

            for wheel, suffix, data in [
                (backend, "torch_aurora/hf_patch.py", b""),
                (backend, "torch_aurora/hiprtc-compile", b"#!/bin/sh\n"),
                (backend, "torch_aurora/hipvk.py", b""),
                (backend, "/METADATA", b'Requires-Dist: transformers>=4.50; extra == "hf"\n'),
                (training, "/entry_points.txt", b"\n[torch.backends]\naurora = aurora_training:_bad\n"),
                (training, "aurora_training/_C.so", b""),
                (training, "aurora_training/hiprtc-compile", b"#!/bin/sh\n"),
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

            # Dropping a required backend module or breaking paired version bounds must fail.
            with tempfile.TemporaryDirectory() as tmp_missing:
                missing = Path(tmp_missing)
                shutil.copy2(training, missing)
                with zipfile.ZipFile(backend) as src, zipfile.ZipFile(missing / backend.name, "w") as dst:
                    for name in src.namelist():
                        if name != "torch_aurora/_compile_training.py":
                            dst.writestr(name, src.read(name))
                self.assertNotEqual(run(missing).returncode, 0)

            with tempfile.TemporaryDirectory() as tmp_mismatch:
                mismatch = Path(tmp_mismatch)
                shutil.copy2(backend, mismatch)
                with zipfile.ZipFile(training) as src, zipfile.ZipFile(mismatch / training.name, "w") as dst:
                    for name in src.namelist():
                        raw = src.read(name)
                        if name.endswith("/METADATA"):
                            updated = re.sub(rb"(?m)^Version: .+$", b"Version: 99.0.0", raw, count=1)
                            self.assertNotEqual(updated, raw)
                            raw = updated
                        dst.writestr(name, raw)
                self.assertNotEqual(run(mismatch).returncode, 0)

    def test_cmake_warm_opt_out_removes_dist_info(self):
        cmake_text = CMAKE_FILE.read_text()
        self.assertIn('file(REMOVE_RECURSE "${training_metadata}")', cmake_text)
        self.assertNotIn('file(REMOVE "${training_metadata}/entry_points.txt"', cmake_text)

        cmake = shutil.which("cmake")
        cxx = (
            shutil.which(os.environ["CXX"])
            if os.environ.get("CXX")
            else (shutil.which("c++") or shutil.which("g++") or shutil.which("clang++"))
        )
        py_include = sysconfig.get_path("include")
        has_py_headers = bool(py_include and (Path(py_include) / "Python.h").is_file())
        if not (cmake and cxx and has_py_headers):
            if os.environ.get("AURORA_REQUIRE_CMAKE_TEST") == "1":
                self.fail(
                    f"CMake configure test prerequisites missing: cmake={cmake!r}, "
                    f"cxx={cxx!r}, py_include={py_include!r}"
                )
            self.skipTest("requires cmake, a C++ compiler, and Python.h")

        with tempfile.TemporaryDirectory(prefix="aurora-cmake-optout-") as tmp:
            root = Path(tmp)
            torch_dir = root / "torch"
            (torch_dir / "Torch").mkdir(parents=True)
            (torch_dir / "Torch" / "TorchConfig.cmake").write_text('set(TORCH_LIBRARIES "")\n')

            sdk_dir = root / "sdk"
            (sdk_dir / "lib" / "cmake" / "AuroraHIP").mkdir(parents=True)
            (sdk_dir / "lib" / "cmake" / "AuroraHIP" / "AuroraHIPConfig.cmake").write_text(
                "foreach(_t runtime blas miopen train)\n"
                "  if(NOT TARGET AuroraHIP::${_t})\n"
                "    add_library(AuroraHIP::${_t} INTERFACE IMPORTED)\n"
                "  endif()\n"
                "endforeach()\n"
            )
            (sdk_dir / "bin").mkdir(parents=True)
            hipcc = sdk_dir / "bin" / "hipcc"
            hipcc.write_text("#!/bin/sh\nexit 0\n")
            hipcc.chmod(0o755)

            build_dir = root / "build"
            base_cmd = [
                cmake,
                "-S",
                str(REPO / "torch_aurora"),
                "-B",
                str(build_dir),
                f"-DAURORA_HIP_PREFIX={sdk_dir}",
                f"-DCMAKE_PREFIX_PATH={torch_dir}",
                f"-DPython3_EXECUTABLE={sys.executable}",
            ]

            def configure(training_enabled: bool):
                res = subprocess.run(
                    [*base_cmd, f"-DAURORA_BUILD_TRAINING_PACKAGE={'ON' if training_enabled else 'OFF'}"],
                    text=True,
                    capture_output=True,
                    timeout=120,
                )
                self.assertEqual(res.returncode, 0, f"{res.stdout}\n{res.stderr}")

            # 1. Warm configure with training package enabled creates symlink + valid .dist-info.
            configure(True)
            training_link = build_dir / "aurora_training"
            dist_info = build_dir / "aurora_training_dev-0.dist-info"
            self.assertTrue(training_link.is_symlink())
            self.assertTrue((dist_info / "METADATA").is_file())
            self.assertTrue((dist_info / "entry_points.txt").is_file())
            dists = list(md.distributions(path=[str(build_dir)]))
            self.assertEqual(len(dists), 1)
            self.assertEqual(dists[0].metadata["Name"], "aurora-training-dev")
            eps = [ep for ep in dists[0].entry_points if ep.group == "torch_aurora.extensions.v1"]
            self.assertEqual([(ep.name, ep.value) for ep in eps], [("training", "aurora_training")])

            # 2. Warm reconfigure with training opted out removes symlink, stale moved modules,
            #    and the entire .dist-info directory (no empty .dist-info left on PYTHONPATH).
            stale_moved = build_dir / "torch_aurora" / "hf_patch.py"
            stale_moved.write_text("# stale combined-package leftover\n")
            configure(False)
            self.assertFalse(training_link.exists())
            self.assertFalse(training_link.is_symlink())
            self.assertFalse(dist_info.exists())
            self.assertFalse(stale_moved.exists())
            self.assertTrue((build_dir / "torch_aurora" / "__init__.py").is_file())
            self.assertEqual(list(md.distributions(path=[str(build_dir)])), [])

            # 3. Re-enabling in the same warm build directory restores discovery cleanly.
            configure(True)
            self.assertTrue(training_link.is_symlink())
            self.assertTrue((dist_info / "METADATA").is_file())
            self.assertTrue((dist_info / "entry_points.txt").is_file())
            self.assertEqual(len(list(md.distributions(path=[str(build_dir)]))), 1)


if __name__ == "__main__":
    unittest.main()
