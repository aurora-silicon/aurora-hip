#!/usr/bin/env python3
"""Check local wheel pairs on an Aurora device across pre-provisioned PyTorch environments."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

REPO = Path(__file__).resolve().parents[1]
TESTS = REPO / "torch_aurora" / "tests"
TRAINING_TESTS = REPO / "training" / "tests"
CHECK_WHEELS = REPO / "packaging" / "check_wheels.py"
WHEEL_BUILDER = REPO / "packaging" / "build-torch-aurora-wheel.sh"

MODES = ("backend-only", "paired")

COMPILER_TESTS = (
    TESTS / "test_compiler_ops.py",
    TESTS / "test_operator_contract.py",
    TESTS / "test_replay_ownership.py",
    TESTS / "test_jit_plan.py",
    TESTS / "test_compile_rms.py",
    TESTS / "test_compile_ce.py",
    TESTS / "test_compile_sdpa.py",
    TESTS / "test_compile_transformer.py",
    TESTS / "test_wave3_compile.py",
)

PAIRED_TESTS = (
    TESTS / "test_training_package.py",
    TRAINING_TESTS / "test_model_patches.py",
    TESTS / "test_auto_training.py",
    TESTS / "test_hf_training_policy.py",
    TESTS / "test_window_attention.py",
    TESTS / "test_wave3_peft.py",
)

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
import importlib.metadata as md, json, os, pathlib, platform, shutil, sys, torch

def _is_exec(path):
    return path.is_file() and os.access(path, os.X_OK)

def _find_hiprtc():
    explicit = os.environ.get("AURORA_HIPRTC_COMPILER")
    if explicit:
        if os.sep in explicit or (os.altsep and os.altsep in explicit):
            p = pathlib.Path(explicit)
            if not _is_exec(p):
                raise RuntimeError(f"AURORA_HIPRTC_COMPILER is not executable: {explicit}")
            return p
        found = shutil.which(explicit)
        if not found:
            raise RuntimeError(f"AURORA_HIPRTC_COMPILER not found on PATH: {explicit}")
        return pathlib.Path(found)
    prefix = os.environ.get("AURORA_HIP_PREFIX")
    if prefix:
        cand = pathlib.Path(prefix) / "bin" / "hiprtc-compile"
        if _is_exec(cand):
            return cand
    roots = []
    try:
        for line in pathlib.Path("/proc/self/maps").read_text().splitlines():
            parts = line.split(None, 5)
            if len(parts) == 6:
                mapped = pathlib.Path(parts[5].strip())
                if mapped.name.startswith("libaurora_hip.so") and mapped.parent not in roots:
                    roots.append(mapped.parent)
    except OSError:
        pass
    exe_dir = pathlib.Path(sys.executable).resolve().parent
    if exe_dir not in roots:
        roots.append(exe_dir)
    for root in roots:
        for rel in (".", "../bin", "../tools", "tools"):
            cand = (root / rel / "hiprtc-compile").resolve()
            if _is_exec(cand):
                return cand
    found = shutil.which("hiprtc-compile")
    return pathlib.Path(found) if found else None

def _opt_version(dist_name):
    try:
        return md.version(dist_name)
    except md.PackageNotFoundError:
        return None

if "torch_aurora" not in sys.modules or "transformers" in sys.modules:
    raise RuntimeError("Expected Aurora autoload without eager Transformers imports")
au = torch.aurora
paired = sys.argv[1] == "paired"
need_jit = sys.argv[2] == "1"
if not au.is_available() or hasattr(au, "patch_hf") != paired:
    raise RuntimeError("Missing Aurora device or unexpected training API")
if paired:
    import aurora_training, transformers, peft
    if au.patch_hf is not aurora_training.patch_hf:
        raise RuntimeError("Training API mismatch")
pkg_dir = pathlib.Path(au.__file__).resolve().parent
bundled_libs = any(p.name.startswith("libaurora_") and ".so" in p.name for p in pkg_dir.iterdir())
hiprtc = _find_hiprtc()
if need_jit:
    if hiprtc is None:
        raise RuntimeError(
            "Missing runtime HIPRTC JIT tool (hiprtc-compile). Bundled torch-aurora wheels "
            "include runtime shared libraries only; add the SDK bin directory to PATH, pass "
            "--sdk-prefix, set AURORA_HIP_PREFIX or AURORA_HIPRTC_COMPILER, or pass --no-compiler-tests."
        )
    if not (hiprtc.resolve().parent / "hipvk.py").is_file():
        raise RuntimeError(f"HIPRTC helper hipvk.py missing alongside {hiprtc}")
print(json.dumps({
    "python_version": platform.python_version(),
    "torch": torch.__version__,
    "torch_aurora": _opt_version("torch-aurora"),
    "aurora_training": _opt_version("aurora-training") if paired else None,
    "transformers": _opt_version("transformers") if paired else None,
    "peft": _opt_version("peft") if paired else None,
    "safetensors": _opt_version("safetensors") if paired else None,
    "kernels": _opt_version("kernels") if paired else None,
    "device": au.get_device_name(),
    "bundled_libs": bundled_libs,
    "hiprtc_compiler": str(hiprtc) if hiprtc is not None else None,
}))
"""


def wheel(directory: Path, name: str) -> Path:
    matches = sorted(directory.glob(f"{name}-*.whl"))
    if len(matches) != 1:
        raise ValueError(f"Expected one {name} wheel in {directory}, found {len(matches)}")
    return matches[0]


def parse_cell_spec(spec: str, *, allow_omitted_wheels: bool = False) -> tuple[Path, Path | None]:
    executable, sep, path = spec.partition("=")
    if not executable:
        raise ValueError("Expected --cell PYTHON=WHEEL_DIR")
    if not sep:
        if not allow_omitted_wheels:
            raise ValueError("Expected --cell PYTHON=WHEEL_DIR (or pass --build-wheels)")
        # Do not resolve the venv's interpreter symlink to system Python.
        return Path(executable).expanduser().absolute(), None
    if not path:
        raise ValueError("Expected --cell PYTHON=WHEEL_DIR")
    return Path(executable).expanduser().absolute(), Path(path).expanduser().resolve()


def select_test_suites(mode: str, *, compiler_tests: bool = True) -> list[tuple[str, list[str]]]:
    if mode == "backend-only":
        suites = [("standalone", [str(TESTS / "test_training_package.py"), "-k", "standalone"])]
    elif mode == "paired":
        suites = [("paired", [str(path) for path in PAIRED_TESTS])]
    else:
        raise ValueError(f"Unsupported mode: {mode}")
    if compiler_tests:
        suites.append(("compiler", [str(path) for path in COMPILER_TESTS]))
    return suites


def build_child_env(
    base_env: dict[str, str],
    *,
    sdk_prefix: Path | None = None,
    hiprtc_compiler: Path | None = None,
) -> dict[str, str]:
    env = {
        key: value
        for key, value in base_env.items()
        if key not in ("PYTHONPATH", "TORCH_AURORA_SRC", "TORCH_AURORA_BUILD_DIR")
    }
    env.update(
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PIP_DISABLE_PIP_VERSION_CHECK="1",
        TORCH_DEVICE_BACKEND_AUTOLOAD="1",
        TORCH_AURORA_AUTO_TRAINING="1",
    )
    if sdk_prefix is not None:
        env["AURORA_HIP_PREFIX"] = str(sdk_prefix)
        sdk_bin = str(sdk_prefix / "bin")
        env["PATH"] = os.pathsep.join(filter(None, [sdk_bin, env.get("PATH")]))
        if hiprtc_compiler is None:
            env.pop("AURORA_HIPRTC_COMPILER", None)
    if hiprtc_compiler is not None:
        env["AURORA_HIPRTC_COMPILER"] = str(hiprtc_compiler)
    return env


def validate_host_tools(
    *,
    sdk_prefix: Path | None,
    hiprtc_compiler: Path | None,
    build_wheels: bool,
    compiler_tests: bool,
) -> None:
    if sdk_prefix is not None:
        if not sdk_prefix.is_dir():
            raise ValueError(f"Aurora HIP SDK prefix does not exist: {sdk_prefix}")
        if build_wheels:
            cfg = sdk_prefix / "lib" / "cmake" / "AuroraHIP" / "AuroraHIPConfig.cmake"
            hipcc = sdk_prefix / "bin" / "hipcc"
            if not cfg.is_file():
                raise ValueError(f"AuroraHIP CMake package not found at {cfg}")
            if not (hipcc.is_file() and os.access(hipcc, os.X_OK)):
                raise ValueError(f"hipcc not found or not executable at {hipcc}")
        if compiler_tests and hiprtc_compiler is None:
            rtc = sdk_prefix / "bin" / "hiprtc-compile"
            if not (rtc.is_file() and os.access(rtc, os.X_OK)):
                raise ValueError(
                    f"HIPRTC JIT tool hiprtc-compile not found at {rtc} "
                    "(pass --hiprtc-compiler PATH or --no-compiler-tests)"
                )
            if not (rtc.resolve().parent / "hipvk.py").is_file():
                raise ValueError(f"HIPRTC helper hipvk.py missing alongside {rtc}")
    if hiprtc_compiler is not None:
        if not (hiprtc_compiler.is_file() and os.access(hiprtc_compiler, os.X_OK)):
            raise ValueError(f"hiprtc-compile not found or not executable: {hiprtc_compiler}")
        if not (hiprtc_compiler.resolve().parent / "hipvk.py").is_file():
            raise ValueError(f"HIPRTC helper hipvk.py missing alongside {hiprtc_compiler}")


def parse_junit_report(report: Path, suite_name: str) -> int:
    cases = ET.parse(report).findall(".//testcase")
    skipped = [case.get("name") for case in cases if case.find("skipped") is not None]
    failed = [
        case.get("name")
        for case in cases
        if case.find("failure") is not None or case.find("error") is not None
    ]
    if not cases or skipped or failed:
        raise RuntimeError(
            f"Incomplete {suite_name} compatibility run: {len(cases)} tests, "
            f"failed {failed}, skipped {skipped}"
        )
    return len(cases)


def validate_distinct_versions(results: list[dict], modes: tuple[str, ...]) -> None:
    key_mode = "paired" if "paired" in modes else modes[0]
    seen: dict[tuple[str | None, str | None], str] = {}
    for row in results:
        if row.get("mode") != key_mode or "error" in row:
            continue
        key = (row.get("torch"), row.get("transformers"))
        first_python = seen.get(key)
        if first_python is not None:
            row["error"] = (
                f"Duplicate framework versions across cells ({key_mode}): "
                f"torch={key[0]}, transformers={key[1]} already tested by {first_python}"
            )
        else:
            seen[key] = row["python"]


def build_cell_wheels(
    python: Path,
    wheel_dir: Path,
    *,
    sdk_prefix: Path,
    bundle_libs: bool = False,
    backend_only: bool = False,
    jobs: int | None = None,
    timeout: int = 1800,
) -> None:
    wheel_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="aurora-wheel-out-") as tmp_out:
        cmd = [
            str(WHEEL_BUILDER),
            "--prefix",
            str(sdk_prefix),
            "--python",
            str(python),
            "--out-dir",
            tmp_out,
        ]
        if bundle_libs:
            cmd.append("--bundle-libs")
        if backend_only:
            cmd.append("--backend-only")
        if jobs is not None:
            cmd.extend(["--jobs", str(jobs)])
        subprocess.run(cmd, cwd=REPO, check=True, timeout=timeout)
        built = sorted(Path(tmp_out).glob("*.whl"))
        for old in list(wheel_dir.glob("torch_aurora-*.whl")) + list(wheel_dir.glob("aurora_training-*.whl")):
            old.unlink()
        for whl in built:
            shutil.copy2(whl, wheel_dir / whl.name)


def check(
    python: Path,
    directory: Path,
    mode: str,
    work: Path,
    *,
    compiler_tests: bool = True,
    sdk_prefix: Path | None = None,
    hiprtc_compiler: Path | None = None,
    modes: tuple[str, ...] = MODES,
    timeout: int = 600,
) -> dict:
    started = time.monotonic()
    env = build_child_env(os.environ, sdk_prefix=sdk_prefix, hiprtc_compiler=hiprtc_compiler)

    def run_checked(*args):
        result = subprocess.run(
            [str(python), *args],
            cwd=work,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )
        if result.returncode != 0:
            if result.stderr:
                sys.stderr.write(result.stderr)
            lines = (result.stderr or result.stdout).strip().splitlines()
            raise RuntimeError(lines[-1] if lines else f"Command failed with exit status {result.returncode}")
        return result.stdout

    def run(*args, capture: bool = False):
        if capture:
            stdout = run_checked(*args)
            lines = stdout.strip().splitlines()
            if not lines:
                raise RuntimeError(f"Command produced no output: {args}")
            return lines[-1]
        subprocess.run(
            [str(python), *args],
            cwd=work,
            env=env,
            check=True,
            text=True,
            timeout=timeout,
        )
        return None

    if not directory.is_dir():
        raise ValueError(f"Wheel directory does not exist: {directory}")

    # Validate wheel ownership, tags, entry points, and version pairing before staging.
    all_wheels = list(directory.glob("*.whl"))
    backend_only_dir = ("paired" not in modes) and len(all_wheels) == 1
    run_checked("-I", str(CHECK_WHEELS), str(directory), "1" if backend_only_dir else "0")

    lib = run("-c", BASE, capture=True)
    wheels = [wheel(directory, "torch_aurora")]
    if mode == "paired":
        wheels.append(wheel(directory, "aurora_training"))

    stage = work / "site"
    run(
        "-m", "pip", "install", "-q", "--no-deps", "--no-compile", "--no-index",
        "--target", str(stage), *[str(w) for w in wheels],
    )
    env["PYTHONPATH"] = str(stage)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [lib, env.get("LD_LIBRARY_PATH")]))
    run_checked("-m", "pip", "check")
    versions = json.loads(run("-c", PROBE, mode, "1" if compiler_tests else "0", capture=True))

    total_passed = 0
    suite_counts: dict[str, int] = {}
    for suite_name, pytest_args in select_test_suites(mode, compiler_tests=compiler_tests):
        report = work / f"{suite_name}.xml"
        run(
            "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider",
            "--junitxml", str(report), *pytest_args,
        )
        passed = parse_junit_report(report, suite_name)
        suite_counts[suite_name] = passed
        total_passed += passed

    return {
        **versions,
        "compiler_tests": compiler_tests,
        "passed": total_passed,
        "suites": suite_counts,
        "duration_s": round(time.monotonic() - started, 2),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cell",
        action="append",
        required=True,
        metavar="PYTHON[=WHEEL_DIR]",
        help="Environment and wheel directory (WHEEL_DIR may be omitted when --build-wheels is set)",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=MODES,
        default=list(MODES),
        help="Install modes to test for each cell (default: backend-only paired)",
    )
    parser.add_argument(
        "--no-compiler-tests",
        action="store_true",
        help="Skip torch.compile / HIPRTC compiler tests (eager-only compatibility run)",
    )
    parser.add_argument(
        "--sdk-prefix",
        type=Path,
        help="Installed Aurora HIP SDK prefix (used for --build-wheels and runtime HIPRTC lookup)",
    )
    parser.add_argument(
        "--hiprtc-compiler",
        type=Path,
        help="Explicit path to hiprtc-compile (sets AURORA_HIPRTC_COMPILER)",
    )
    parser.add_argument(
        "--build-wheels",
        action="store_true",
        help="Build fresh wheels for each cell via packaging/build-torch-aurora-wheel.sh before testing",
    )
    parser.add_argument(
        "--bundle-libs",
        action="store_true",
        help="Pass --bundle-libs when building wheels with --build-wheels",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        help="Parallel build jobs forwarded to build-torch-aurora-wheel.sh with --build-wheels",
    )
    parser.add_argument(
        "--min-cells",
        type=int,
        default=1,
        help="Minimum number of --cell entries required (use 2 for the two-version local gate)",
    )
    parser.add_argument(
        "--require-distinct-versions",
        action="store_true",
        help="Fail if multiple cells report duplicate framework version pairs",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="Per-command timeout in seconds (default: 600)",
    )
    parser.add_argument("--json", type=Path, help="Write a machine-readable report")
    args = parser.parse_args(argv)

    modes = tuple(dict.fromkeys(args.modes))
    compiler_tests = not args.no_compiler_tests

    if args.min_cells < 1:
        parser.error("--min-cells must be at least 1")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if len(args.cell) < args.min_cells:
        parser.error(f"Expected at least {args.min_cells} --cell entries (--min-cells {args.min_cells})")
    if args.bundle_libs and not args.build_wheels:
        parser.error("--bundle-libs requires --build-wheels")
    if args.jobs is not None and not args.build_wheels:
        parser.error("--jobs requires --build-wheels")

    parsed_cells: list[tuple[Path, Path | None]] = []
    for spec in args.cell:
        try:
            parsed_cells.append(parse_cell_spec(spec, allow_omitted_wheels=args.build_wheels))
        except ValueError as exc:
            parser.error(str(exc))

    sdk_prefix = args.sdk_prefix.expanduser().resolve() if args.sdk_prefix else None
    if args.build_wheels and sdk_prefix is None:
        sdk_prefix = Path(os.environ.get("AURORA_HIP_PREFIX", "/usr")).expanduser().resolve()
    hiprtc_compiler = args.hiprtc_compiler.expanduser().resolve() if args.hiprtc_compiler else None

    try:
        validate_host_tools(
            sdk_prefix=sdk_prefix,
            hiprtc_compiler=hiprtc_compiler,
            build_wheels=args.build_wheels,
            compiler_tests=compiler_tests,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    results: list[dict] = []
    for python, target_dir in parsed_cells:
        with tempfile.TemporaryDirectory(prefix="aurora-compat-wheels-") as temp_wheels:
            directory = target_dir if target_dir is not None else Path(temp_wheels)
            build_error: str | None = None
            if args.build_wheels:
                try:
                    build_cell_wheels(
                        python,
                        directory,
                        sdk_prefix=sdk_prefix,
                        bundle_libs=args.bundle_libs,
                        backend_only=("paired" not in modes),
                        jobs=args.jobs,
                        timeout=max(args.timeout, 1800),
                    )
                except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as error:
                    build_error = str(error)

            for mode in modes:
                row = {"python": str(python), "wheels": str(directory), "mode": mode}
                if build_error is not None:
                    row["error"] = build_error
                else:
                    try:
                        with tempfile.TemporaryDirectory(prefix="aurora-compat-") as tmp:
                            row.update(
                                check(
                                    python,
                                    directory,
                                    mode,
                                    Path(tmp),
                                    compiler_tests=compiler_tests,
                                    sdk_prefix=sdk_prefix,
                                    hiprtc_compiler=hiprtc_compiler,
                                    modes=modes,
                                    timeout=args.timeout,
                                )
                            )
                    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as error:
                        row["error"] = str(error)
                print(json.dumps(row), flush=True)
                results.append(row)

    if args.require_distinct_versions:
        before_errors = {i for i, r in enumerate(results) if "error" in r}
        validate_distinct_versions(results, modes)
        for i, row in enumerate(results):
            if i not in before_errors and "error" in row:
                print(f"error: {row['error']}", file=sys.stderr)

    if args.json:
        args.json.write_text(json.dumps(results, indent=2) + "\n")
    return int(any("error" in row for row in results))


if __name__ == "__main__":
    sys.exit(main())
