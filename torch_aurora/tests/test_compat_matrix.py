"""Offline CPU unit tests for tools/compat_matrix.py gate and JIT logic."""

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
COMPAT_SCRIPT = REPO / "tools" / "compat_matrix.py"


def _load_compat_matrix():
    spec = importlib.util.spec_from_file_location("aurora_compat_matrix", COMPAT_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


compat = _load_compat_matrix()


class CompatMatrixTests(unittest.TestCase):
    def test_parse_cell_spec_preserves_venv_symlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real_py = root / "real_python"
            real_py.write_text("")
            venv_bin = root / "venv" / "bin"
            venv_bin.mkdir(parents=True)
            venv_py = venv_bin / "python"
            venv_py.symlink_to(real_py)
            wheels = root / "wheels"
            wheels.mkdir()

            py, whl_dir = compat.parse_cell_spec(f"{venv_py}={wheels}")
            self.assertEqual(py, venv_py)
            self.assertNotEqual(py, real_py)
            self.assertEqual(whl_dir, wheels.resolve())

            py_only, whl_none = compat.parse_cell_spec(str(venv_py), allow_omitted_wheels=True)
            self.assertEqual(py_only, venv_py)
            self.assertIsNone(whl_none)

            with self.assertRaises(ValueError):
                compat.parse_cell_spec(str(venv_py), allow_omitted_wheels=False)
            with self.assertRaises(ValueError):
                compat.parse_cell_spec(f"{venv_py}=")
            with self.assertRaises(ValueError):
                compat.parse_cell_spec(f"={wheels}")

    def test_select_test_suites_and_repo_files_exist(self):
        for path in (*compat.COMPILER_TESTS, *compat.PAIRED_TESTS):
            self.assertTrue(path.is_file(), f"Missing test referenced by compat_matrix.py: {path}")

        standalone_with_compiler = compat.select_test_suites("backend-only", compiler_tests=True)
        self.assertEqual([name for name, _ in standalone_with_compiler], ["standalone", "compiler"])
        self.assertIn("-k", standalone_with_compiler[0][1])
        self.assertIn("standalone", standalone_with_compiler[0][1])
        compiler_names = {Path(p).name for p in standalone_with_compiler[1][1]}
        self.assertEqual(
            compiler_names,
            {
                "test_compiler_ops.py",
                "test_operator_contract.py",
                "test_replay_ownership.py",
                "test_jit_plan.py",
                "test_compile_rms.py",
                "test_compile_ce.py",
                "test_compile_sdpa.py",
                "test_compile_transformer.py",
                "test_wave3_compile.py",
            },
        )

        paired_with_compiler = compat.select_test_suites("paired", compiler_tests=True)
        self.assertEqual([name for name, _ in paired_with_compiler], ["paired", "compiler"])
        paired_names = {Path(p).name for p in paired_with_compiler[0][1]}
        self.assertIn("test_model_patches.py", paired_names)
        self.assertIn("test_training_package.py", paired_names)
        self.assertIn("test_auto_training.py", paired_names)
        self.assertIn("test_wave3_peft.py", paired_names)

        self.assertEqual(
            [name for name, _ in compat.select_test_suites("backend-only", compiler_tests=False)],
            ["standalone"],
        )
        self.assertEqual(
            [name for name, _ in compat.select_test_suites("paired", compiler_tests=False)],
            ["paired"],
        )

    def test_build_child_env_hygiene_and_sdk_overrides(self):
        base = {
            "PATH": "/usr/bin",
            "PYTHONPATH": "/dirty/src",
            "TORCH_AURORA_SRC": "/dirty/ta",
            "TORCH_AURORA_BUILD_DIR": "/dirty/build",
            "AURORA_HIPRTC_COMPILER": "/stale/hiprtc-compile",
            "HOME": "/home/test",
        }
        clean = compat.build_child_env(base)
        self.assertNotIn("PYTHONPATH", clean)
        self.assertNotIn("TORCH_AURORA_SRC", clean)
        self.assertNotIn("TORCH_AURORA_BUILD_DIR", clean)
        self.assertEqual(clean["PYTHONNOUSERSITE"], "1")
        self.assertEqual(clean["PYTHONDONTWRITEBYTECODE"], "1")
        self.assertEqual(clean["TORCH_DEVICE_BACKEND_AUTOLOAD"], "1")
        self.assertEqual(clean["TORCH_AURORA_AUTO_TRAINING"], "1")
        self.assertEqual(clean["AURORA_HIPRTC_COMPILER"], "/stale/hiprtc-compile")

        with_sdk = compat.build_child_env(base, sdk_prefix=Path("/opt/aurora-sdk"))
        self.assertEqual(with_sdk["AURORA_HIP_PREFIX"], "/opt/aurora-sdk")
        self.assertEqual(with_sdk["PATH"], f"/opt/aurora-sdk/bin{os.pathsep}/usr/bin")
        self.assertNotIn("AURORA_HIPRTC_COMPILER", with_sdk)

        with_explicit = compat.build_child_env(
            base,
            sdk_prefix=Path("/opt/aurora-sdk"),
            hiprtc_compiler=Path("/custom/hiprtc-compile"),
        )
        self.assertEqual(with_explicit["AURORA_HIP_PREFIX"], "/opt/aurora-sdk")
        self.assertEqual(with_explicit["AURORA_HIPRTC_COMPILER"], "/custom/hiprtc-compile")

    def test_validate_host_tools_checks_jit_and_sdk(self):
        with tempfile.TemporaryDirectory() as tmp:
            sdk = Path(tmp) / "sdk"
            (sdk / "bin").mkdir(parents=True)
            (sdk / "lib" / "cmake" / "AuroraHIP").mkdir(parents=True)

            # Missing hiprtc-compile fails fast when compiler tests are enabled.
            with self.assertRaisesRegex(ValueError, "hiprtc-compile"):
                compat.validate_host_tools(
                    sdk_prefix=sdk,
                    hiprtc_compiler=None,
                    build_wheels=False,
                    compiler_tests=True,
                )

            # Eager-only run (--no-compiler-tests) does not require hiprtc-compile.
            compat.validate_host_tools(
                sdk_prefix=sdk,
                hiprtc_compiler=None,
                build_wheels=False,
                compiler_tests=False,
            )

            # Executable hiprtc-compile without sibling hipvk.py must still fail clearly.
            rtc = sdk / "bin" / "hiprtc-compile"
            rtc.write_text("#!/bin/sh\nexit 0\n")
            rtc.chmod(0o755)
            with self.assertRaisesRegex(ValueError, "hipvk.py"):
                compat.validate_host_tools(
                    sdk_prefix=sdk,
                    hiprtc_compiler=None,
                    build_wheels=False,
                    compiler_tests=True,
                )

            (sdk / "bin" / "hipvk.py").write_text("# translator\n")
            compat.validate_host_tools(
                sdk_prefix=sdk,
                hiprtc_compiler=None,
                build_wheels=False,
                compiler_tests=True,
            )

            # --build-wheels requires AuroraHIPConfig.cmake and executable hipcc.
            with self.assertRaisesRegex(ValueError, "AuroraHIPConfig.cmake"):
                compat.validate_host_tools(
                    sdk_prefix=sdk,
                    hiprtc_compiler=None,
                    build_wheels=True,
                    compiler_tests=True,
                )
            (sdk / "lib" / "cmake" / "AuroraHIP" / "AuroraHIPConfig.cmake").write_text("")
            with self.assertRaisesRegex(ValueError, "hipcc"):
                compat.validate_host_tools(
                    sdk_prefix=sdk,
                    hiprtc_compiler=None,
                    build_wheels=True,
                    compiler_tests=True,
                )
            hipcc = sdk / "bin" / "hipcc"
            hipcc.write_text("#!/bin/sh\nexit 0\n")
            hipcc.chmod(0o755)
            compat.validate_host_tools(
                sdk_prefix=sdk,
                hiprtc_compiler=None,
                build_wheels=True,
                compiler_tests=True,
            )

    def test_parse_junit_report_rejects_skips_failures_and_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            xml = Path(tmp) / "report.xml"
            xml.write_text('<testsuite><testcase name="a"/><testcase name="b"/></testsuite>')
            self.assertEqual(compat.parse_junit_report(xml, "compiler"), 2)

            xml.write_text('<testsuite><testcase name="a"><skipped message="no gpu"/></testcase></testsuite>')
            with self.assertRaisesRegex(RuntimeError, "skipped"):
                compat.parse_junit_report(xml, "compiler")

            xml.write_text('<testsuite><testcase name="a"><failure message="boom"/></testcase></testsuite>')
            with self.assertRaisesRegex(RuntimeError, "failed"):
                compat.parse_junit_report(xml, "compiler")

            xml.write_text("<testsuite/>")
            with self.assertRaisesRegex(RuntimeError, "0 tests"):
                compat.parse_junit_report(xml, "compiler")

    def test_validate_distinct_versions_and_main_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = root / "compat-report.json"

            # --min-cells 2 rejects a single cell at CLI parse time.
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as cm:
                    compat.main(["--min-cells", "2", "--cell", "/env1/python=/w1"])
            self.assertEqual(cm.exception.code, 2)

            # Distinct two-version gate succeeds and writes 4 rows (2 cells x 2 modes).
            fake_versions = {
                "/env1/python": ("2.15.0", "5.25.0"),
                "/env2/python": ("2.16.0", "5.27.0"),
            }

            def fake_check(python, directory, mode, work, **kwargs):
                pt, hf = fake_versions[str(python)]
                return {
                    "torch": pt,
                    "transformers": hf if mode == "paired" else None,
                    "compiler_tests": kwargs["compiler_tests"],
                    "passed": 10 if mode == "backend-only" else 25,
                    "suites": {"standalone": 1, "compiler": 9} if mode == "backend-only" else {"paired": 16, "compiler": 9},
                }

            with patch.object(compat, "check", side_effect=fake_check), contextlib.redirect_stdout(io.StringIO()):
                rc = compat.main([
                    "--min-cells", "2",
                    "--require-distinct-versions",
                    "--cell", "/env1/python=/w1",
                    "--cell", "/env2/python=/w2",
                    "--json", str(report),
                ])
            self.assertEqual(rc, 0)
            rows = json.loads(report.read_text())
            self.assertEqual(len(rows), 4)
            self.assertTrue(all("error" not in r for r in rows))

            # Duplicate versions across 2 cells fail the distinct-version gate and record error in JSON.
            fake_versions["/env2/python"] = ("2.15.0", "5.25.0")
            with (
                patch.object(compat, "check", side_effect=fake_check),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                rc_dup = compat.main([
                    "--min-cells", "2",
                    "--require-distinct-versions",
                    "--cell", "/env1/python=/w1",
                    "--cell", "/env2/python=/w2",
                    "--json", str(report),
                ])
            self.assertEqual(rc_dup, 1)
            dup_rows = json.loads(report.read_text())
            errors = [r["error"] for r in dup_rows if "error" in r]
            self.assertEqual(len(errors), 1)
            self.assertIn("Duplicate framework versions", errors[0])


if __name__ == "__main__":
    unittest.main()
