"""Check wheel ownership, paired dependencies, bundled libs, and entry points."""

import argparse
import configparser
from email.parser import Parser
from pathlib import Path
import sys
import zipfile

try:
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name as norm
    from packaging.version import Version
except ImportError:
    from setuptools._vendor.packaging.requirements import Requirement
    from setuptools._vendor.packaging.utils import canonicalize_name as norm
    from setuptools._vendor.packaging.version import Version

HF_DEPS = {"transformers", "peft", "safetensors"}
REQUIRED_BACKEND_MODULES = {
    "torch_aurora/__init__.py",
    "torch_aurora/_compile_training.py",
    "torch_aurora/_compiler_ops.py",
    "torch_aurora/_dynamo_hooks.py",
    "torch_aurora/_extensions.py",
    "torch_aurora/_replay.py",
    "torch_aurora/_training.py",
    "torch_aurora/ane.py",
    "torch_aurora/compile.py",
    "torch_aurora/fp8.py",
    "torch_aurora/gdn.py",
    "torch_aurora/profiler.py",
}
MOVED_TRAINING_MODULES = ("hf_patch", "modernbert", "optim", "qlora")
REQUIRED_TRAINING_MODULES = (
    "__init__",
    "_compile",
    "_training",
    "ane",
    "fp8",
    "hf_patch",
    "modernbert",
    "optim",
    "qlora",
)
# Host SDK compiler tools belong in the Aurora HIP SDK prefix, never inside Python wheels.
FORBIDDEN_JIT_TOOLS = {
    "hipcc",
    "hiprtc-compile",
    "hipvk.py",
    "hip_clang_spv.py",
    "hip_spv_ir.py",
    "hip_spv_wmma.py",
    "hip_spv_recursion.py",
}


def inspect_wheel(path: Path, pkg: str):
    with zipfile.ZipFile(path) as zf:
        files = zf.namelist()
        dist_infos = {n.split("/", 1)[0] for n in files if n.split("/", 1)[0].endswith(".dist-info")}
        if len(dist_infos) != 1:
            raise ValueError(f"Expected one .dist-info directory in {path.name}, found {sorted(dist_infos)}")
        (dist_info,) = dist_infos
        if not dist_info.startswith(f"{pkg}-") or any(not n.startswith((f"{pkg}/", f"{dist_info}/")) for n in files):
            raise ValueError(f"Unexpected wheel contents in {path.name}")
        for required_meta in ("METADATA", "WHEEL", "RECORD"):
            if f"{dist_info}/{required_meta}" not in files:
                raise ValueError(f"Missing {dist_info}/{required_meta} in {path.name}")
        leaked_jit = sorted({Path(n).name for n in files if Path(n).name in FORBIDDEN_JIT_TOOLS})
        if leaked_jit:
            raise ValueError(f"Host HIPRTC/HIPCC tools must not ship in {path.name}: {leaked_jit}")
        meta = Parser().parsestr(zf.read(f"{dist_info}/METADATA").decode())
        wheel = Parser().parsestr(zf.read(f"{dist_info}/WHEEL").decode())
        ep = configparser.ConfigParser()
        ep.optionxform = str
        if f"{dist_info}/entry_points.txt" in files:
            ep.read_string(zf.read(f"{dist_info}/entry_points.txt").decode())
    reqs = [Requirement(r) for r in (meta.get_all("Requires-Dist") or [])]
    base = {norm(r.name): r for r in reqs if r.marker is None or r.marker.evaluate({"extra": ""})}
    hf = {
        norm(r.name): r
        for r in reqs
        if r.marker is not None
        and not r.marker.evaluate({"extra": ""})
        and r.marker.evaluate({"extra": "hf"})
    }
    extras = {norm(e) for e in (meta.get_all("Provides-Extra") or [])}
    return files, meta, wheel, ep, base, hf, extras


def verify_wheels(root: Path, backend_only: bool = False, bundled_libs: str = "allow") -> dict:
    if bundled_libs not in ("allow", "require", "forbid"):
        raise ValueError(f"Unsupported bundled_libs policy: {bundled_libs}")

    all_wheels = sorted(root.glob("*.whl"))
    expected_count = 1 if backend_only else 2
    if len(all_wheels) != expected_count:
        raise ValueError(f"Unexpected wheel count in {root}: expected {expected_count}, found {len(all_wheels)}")

    backends = sorted(root.glob("torch_aurora-*.whl"))
    if len(backends) != 1:
        raise ValueError(f"Expected one torch-aurora wheel in {root}, found {len(backends)}")
    backend = backends[0]

    b_files, b_meta, b_wheel, b_ep, b_base, b_hf, b_extras = inspect_wheel(backend, "torch_aurora")
    if backend.name.endswith("-py3-none-any.whl") or (b_wheel.get("Root-Is-Purelib") or "").strip().lower() != "false":
        raise ValueError("Expected platform/ABI-tagged torch-aurora wheel")
    if not (b_meta.get("Requires-Python") or "").strip():
        raise ValueError("Missing Requires-Python metadata in torch-aurora wheel")
    if not any(n.startswith("torch_aurora/_C") and n.endswith(".so") for n in b_files) or not REQUIRED_BACKEND_MODULES.issubset(b_files):
        raise ValueError("Missing torch_aurora native extension or backend modules")
    if any(f"torch_aurora/{m}.py" in b_files for m in MOVED_TRAINING_MODULES):
        raise ValueError("Moved training modules must not ship in torch-aurora wheel")

    bundled_aurora = [n for n in b_files if Path(n).name.startswith("libaurora_") and ".so" in Path(n).name]
    bundled_ane = [n for n in b_files if Path(n).name.startswith("liblily_ane.so")]
    if bundled_libs == "require" and not bundled_aurora:
        raise ValueError("Expected bundled libaurora_*.so in torch-aurora wheel (--bundle-libs)")
    if bundled_libs == "forbid" and (bundled_aurora or bundled_ane):
        raise ValueError(f"Unexpected bundled shared libraries in unbundled torch-aurora wheel: {bundled_aurora + bundled_ane}")

    if set(b_ep.sections()) != {"torch.backends"} or b_ep.get("torch.backends", "aurora", fallback="").strip() != "torch_aurora:_autoload":
        raise ValueError("Invalid entry points in torch-aurora wheel")
    if "torch" not in b_base or (set(b_base) & ({"aurora-training"} | HF_DEPS)) or (set(b_hf) & HF_DEPS):
        raise ValueError("Invalid dependency boundary in torch-aurora wheel")
    if "hf" not in b_extras:
        raise ValueError("torch-aurora wheel must declare the hf extra")
    at_req = b_hf.get("aurora-training")
    if at_req is None or "hf" not in {norm(e) for e in at_req.extras} or not str(at_req.specifier):
        raise ValueError("torch-aurora[hf] must require a versioned aurora-training[hf]")

    summary = {
        "torch_aurora_wheel": backend.name,
        "torch_aurora_version": b_meta["Version"],
        "bundled_libs": bool(bundled_aurora),
        "aurora_training_wheel": None,
        "aurora_training_version": None,
    }

    if not backend_only:
        trainings = sorted(root.glob("aurora_training-*-py3-none-any.whl"))
        if len(trainings) != 1:
            raise ValueError(f"Expected one pure-Python aurora-training wheel in {root}, found {len(trainings)}")
        training = trainings[0]
        t_files, t_meta, t_wheel, t_ep, t_base, t_hf, t_extras = inspect_wheel(training, "aurora_training")
        if (t_wheel.get("Root-Is-Purelib") or "").strip().lower() != "true" or any(
            n.endswith((".so", ".pyd", ".dylib")) for n in t_files
        ):
            raise ValueError("Expected pure-Python aurora-training wheel")
        if not (t_meta.get("Requires-Python") or "").strip():
            raise ValueError("Missing Requires-Python metadata in aurora-training wheel")
        if any(f"aurora_training/{m}.py" not in t_files for m in REQUIRED_TRAINING_MODULES):
            raise ValueError("Training wheel is missing expected modules")
        if set(t_ep.sections()) != {"torch_aurora.extensions.v1"} or t_ep.get("torch_aurora.extensions.v1", "training", fallback="").strip() != "aurora_training":
            raise ValueError("Invalid entry points in aurora-training wheel")
        ta_req = t_base.get("torch-aurora")
        if "torch" not in t_base or ta_req is None or not str(ta_req.specifier) or (set(t_base) & HF_DEPS) or not (HF_DEPS <= set(t_hf)):
            raise ValueError("Invalid dependency boundary in aurora-training wheel")
        if "hf" not in t_extras:
            raise ValueError("aurora-training wheel must declare the hf extra")
        if not ta_req.specifier.contains(Version(b_meta["Version"]), prereleases=True) or not at_req.specifier.contains(
            Version(t_meta["Version"]), prereleases=True
        ):
            raise ValueError("Built torch-aurora and aurora-training versions are incompatible")
        summary["aurora_training_wheel"] = training.name
        summary["aurora_training_version"] = t_meta["Version"]

    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory containing built wheel(s)")
    parser.add_argument(
        "backend_only",
        nargs="?",
        default="0",
        choices=("0", "1"),
        help="1 to validate only torch-aurora, 0 (default) to validate the paired wheels",
    )
    parser.add_argument(
        "--bundled-libs",
        choices=("allow", "require", "forbid"),
        default="allow",
        help="Policy for bundled runtime libaurora_*.so libraries inside torch-aurora",
    )
    args = parser.parse_args(argv)
    try:
        verify_wheels(args.root, backend_only=(args.backend_only == "1"), bundled_libs=args.bundled_libs)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    return 0


if __name__ == "__main__":
    sys.exit(main())
