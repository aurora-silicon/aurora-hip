"""Check wheel ownership, paired dependencies and the device/plugin entry points."""

import configparser, sys, zipfile
from email.parser import Parser
from pathlib import Path
try:
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name as norm
    from packaging.version import Version
except ImportError:
    from setuptools._vendor.packaging.requirements import Requirement
    from setuptools._vendor.packaging.utils import canonicalize_name as norm
    from setuptools._vendor.packaging.version import Version

HF_DEPS = {"transformers", "peft", "safetensors"}

def inspect_wheel(path, pkg):
    with zipfile.ZipFile(path) as zf:
        files = zf.namelist()
        dist_info, = {n.split("/", 1)[0] for n in files if n.split("/", 1)[0].endswith(".dist-info")}
        if not dist_info.startswith(f"{pkg}-") or any(not n.startswith((f"{pkg}/", f"{dist_info}/")) for n in files):
            raise SystemExit(f"Unexpected wheel contents in {path.name}")
        meta = Parser().parsestr(zf.read(f"{dist_info}/METADATA").decode())
        wheel = Parser().parsestr(zf.read(f"{dist_info}/WHEEL").decode())
        ep = configparser.ConfigParser()
        ep.optionxform = str
        if f"{dist_info}/entry_points.txt" in files:
            ep.read_string(zf.read(f"{dist_info}/entry_points.txt").decode())
    reqs = [Requirement(r) for r in (meta.get_all("Requires-Dist") or [])]
    base = {norm(r.name): r for r in reqs if r.marker is None or r.marker.evaluate({"extra": ""})}
    hf = {norm(r.name): r for r in reqs if r.marker is not None and not r.marker.evaluate({"extra": ""}) and r.marker.evaluate({"extra": "hf"})}
    return files, meta, wheel, ep, base, hf

root, backend_only = Path(sys.argv[1]), sys.argv[2] == "1"
if len(list(root.glob("*.whl"))) != (1 if backend_only else 2):
    raise SystemExit(f"Unexpected wheel count in {root}")
backend, = root.glob("torch_aurora-*.whl")
b_files, b_meta, b_wheel, b_ep, b_base, b_hf = inspect_wheel(backend, "torch_aurora")
if backend.name.endswith("-py3-none-any.whl") or (b_wheel.get("Root-Is-Purelib") or "").strip().lower() != "false":
    raise SystemExit("Expected platform/ABI-tagged torch-aurora wheel")
required = {"torch_aurora/__init__.py", "torch_aurora/_compiler_ops.py", "torch_aurora/_compile_training.py"}
if not any(n.startswith("torch_aurora/_C") and n.endswith(".so") for n in b_files) or not required.issubset(b_files):
    raise SystemExit("Missing torch_aurora native extension or backend modules")
if any(f"torch_aurora/{m}.py" in b_files for m in ("hf_patch", "modernbert", "optim", "qlora")):
    raise SystemExit("Moved training modules must not ship in torch-aurora wheel")
if b_ep.get("torch.backends", "aurora", fallback="").strip() != "torch_aurora:_autoload" or b_ep.has_section("torch_aurora.extensions.v1"):
    raise SystemExit("Invalid entry points in torch-aurora wheel")
if "torch" not in b_base or (set(b_base) & ({"aurora-training"} | HF_DEPS)) or (set(b_hf) & HF_DEPS):
    raise SystemExit("Invalid dependency boundary in torch-aurora wheel")
at_req = b_hf.get("aurora-training")
if at_req is None or "hf" not in {norm(e) for e in at_req.extras} or not str(at_req.specifier):
    raise SystemExit("torch-aurora[hf] must require a versioned aurora-training[hf]")
if not backend_only:
    training, = root.glob("aurora_training-*-py3-none-any.whl")
    t_files, t_meta, t_wheel, t_ep, t_base, t_hf = inspect_wheel(training, "aurora_training")
    if (t_wheel.get("Root-Is-Purelib") or "").strip().lower() != "true" or any(n.endswith((".so", ".pyd", ".dylib")) for n in t_files):
        raise SystemExit("Expected pure-Python aurora-training wheel")
    if any(f"aurora_training/{m}.py" not in t_files for m in ("__init__", "_compile", "_training", "ane", "fp8", "hf_patch", "modernbert", "optim", "qlora")):
        raise SystemExit("Training wheel is missing expected modules")
    if set(t_ep.sections()) != {"torch_aurora.extensions.v1"} or t_ep.get("torch_aurora.extensions.v1", "training", fallback="").strip() != "aurora_training":
        raise SystemExit("Invalid entry points in aurora-training wheel")
    ta_req = t_base.get("torch-aurora")
    if "torch" not in t_base or ta_req is None or not str(ta_req.specifier) or (set(t_base) & HF_DEPS) or not (HF_DEPS <= set(t_hf)):
        raise SystemExit("Invalid dependency boundary in aurora-training wheel")
    if not ta_req.specifier.contains(Version(b_meta["Version"]), prereleases=True) or not at_req.specifier.contains(Version(t_meta["Version"]), prereleases=True):
        raise SystemExit("Built torch-aurora and aurora-training versions are incompatible")
