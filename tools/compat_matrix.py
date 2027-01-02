#!/usr/bin/env python3
"""Check local wheel pairs on a device using pre-provisioned PyTorch environments."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

TESTS = Path(__file__).resolve().parents[1] / "torch_aurora" / "tests"

# Run from an empty directory. Even the initial import of torch can trigger
# torch.backends entry points, so don't inspect it in the parent process.
BASE = """
import importlib.util, pathlib, torch
for name in ("torch_aurora", "aurora_training"):
    if importlib.util.find_spec(name) is not None:
        raise RuntimeError(f"Use a clean environment without {name}")
print(pathlib.Path(torch.__file__).parent / "lib")
"""
PROBE = """
import importlib.metadata as md, json, sys, torch
if "torch_aurora" not in sys.modules or "transformers" in sys.modules:
    raise RuntimeError("Expected Aurora autoload without eager Transformers imports")
au = torch.aurora
paired = sys.argv[1] == "paired"
if not au.is_available() or hasattr(au, "patch_hf") != paired:
    raise RuntimeError("Missing Aurora device or unexpected training API")
if paired:
    import aurora_training, transformers, peft
    if au.patch_hf is not aurora_training.patch_hf:
        raise RuntimeError("Training API mismatch")
print(json.dumps({"torch": torch.__version__, "transformers": md.version("transformers") if paired else None}))
"""


def wheel(directory, name):
    matches = list(directory.glob(f"{name}-*.whl"))
    if len(matches) != 1:
        raise ValueError(f"Expected one {name} wheel in {directory}, found {len(matches)}")
    return matches[0]


def check(python, directory, mode, work):
    env = {key: value for key, value in os.environ.items() if key not in (
        "PYTHONPATH", "TORCH_AURORA_SRC", "TORCH_AURORA_BUILD_DIR",
    )}
    env.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
               TORCH_DEVICE_BACKEND_AUTOLOAD="1", TORCH_AURORA_AUTO_TRAINING="1")

    def run(*args, capture=False):
        result = subprocess.run([python, *args], cwd=work, env=env, check=True,
                                text=True, stdout=subprocess.PIPE if capture else None,
                                timeout=300)
        if capture:
            return result.stdout.strip().splitlines()[-1]

    lib = run("-c", BASE, capture=True)
    wheels = [wheel(directory, "torch_aurora")]
    tests = [TESTS / "test_training_package.py"]
    if mode == "paired":
        wheels.append(wheel(directory, "aurora_training"))
        tests.extend(TESTS / f"test_{name}.py" for name in (
            "auto_training", "hf_training_policy", "window_attention", "wave3_peft",
        ))
    else:
        tests.extend(["-k", "standalone"])

    stage = work / "site"
    run("-m", "pip", "install", "-q", "--no-deps", "--no-compile", "--no-index",
        "--target", stage, *wheels)
    env["PYTHONPATH"] = str(stage)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [lib, env.get("LD_LIBRARY_PATH")]))
    run("-m", "pip", "check")
    versions = json.loads(run("-c", PROBE, mode, capture=True))
    report = work / "tests.xml"
    run("-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider",
        "--junitxml", report, *tests)
    cases = ET.parse(report).findall(".//testcase")
    skipped = [case.get("name") for case in cases if case.find("skipped") is not None]
    if not cases or skipped:
        raise RuntimeError(f"Incomplete compatibility run, {len(cases)} tests, skipped {skipped}")
    return {**versions, "passed": len(cases)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", action="append", required=True, metavar="PYTHON=WHEEL_DIR")
    parser.add_argument("--json", type=Path, help="Write a machine-readable report")
    args = parser.parse_args()
    results = []
    for spec in args.cell:
        executable, sep, path = spec.partition("=")
        if not sep or not executable or not path:
            parser.error("Expected --cell PYTHON=WHEEL_DIR")
        # Do not resolve the venv's interpreter symlink to system Python.
        python = Path(executable).expanduser().absolute()
        directory = Path(path).expanduser().resolve()
        for mode in ("backend-only", "paired"):
            row = {"python": str(python), "wheels": str(directory), "mode": mode}
            try:
                with tempfile.TemporaryDirectory(prefix="aurora-compat-") as tmp:
                    row.update(check(python, directory, mode, Path(tmp)))
            except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as error:
                row["error"] = str(error)
            print(json.dumps(row), flush=True)
            results.append(row)
    if args.json:
        args.json.write_text(json.dumps(results, indent=2) + "\n")
    return int(any("error" in row for row in results))


if __name__ == "__main__":
    sys.exit(main())
