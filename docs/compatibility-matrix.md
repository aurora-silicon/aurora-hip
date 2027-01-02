# Checking PyTorch and Transformers compatibility

Compatibility checking for `torch-aurora` and `aurora-training` runs in two
layers:

1. **Offline CPU CI** ([.github/workflows/packaging-compat.yml](../.github/workflows/packaging-compat.yml))
   runs on ordinary GitHub-hosted CPU runners with read-only permissions
   (`contents: read`) and never executes untrusted pull requests on
   self-hosted Aurora hardware. It verifies split `pyproject.toml` metadata,
   shared wheel setup packaging ([packaging/torch_aurora_setup.py](../packaging/torch_aurora_setup.py)),
   wheel ownership and entry points ([packaging/check_wheels.py](../packaging/check_wheels.py)),
   warm CMake `AURORA_BUILD_TRAINING_PACKAGE` opt-out cleanup (confirming no
   empty `.dist-info` directory remains), and `tools/compat_matrix.py` gate
   logic.
2. **Local Aurora device matrix** ([tools/compat_matrix.py](../tools/compat_matrix.py))
   exercises real standalone and paired wheel installs on an Aurora GPU across
   two pre-provisioned PyTorch and Transformers environments, including the
   compiler tests.

## 1. Reproduce the offline CPU gate locally

This layer needs no GPU, no Aurora HIP SDK build, and no PyTorch install
(only Python 3.10+, `setuptools>=70.1` or `setuptools>=68` with `wheel`,
`tomli` on Python < 3.11, and optionally `cmake` + C++ compiler + `Python.h`
for the live CMake configure opt-out check):

```sh
bash -n packaging/build-torch-aurora-wheel.sh
python3 -B -m unittest -v \
  torch_aurora/tests/test_split_packaging.py \
  torch_aurora/tests/test_compat_matrix.py
```

Or with `pytest` and the live CMake opt-out check required:

```sh
AURORA_REQUIRE_CMAKE_TEST=1 python3 -B -m pytest -v -p no:cacheprovider \
  torch_aurora/tests/test_split_packaging.py \
  torch_aurora/tests/test_compat_matrix.py
```

## 2. Packaging vs. runtime JIT dependencies

Keep the wheel packaging boundary and the host HIPRTC JIT dependency distinct:

- **Wheel build dependencies** (inside each `--python` environment):
  `torch>=2.5`, `setuptools>=70.1` (or `setuptools>=68` with `wheel`), and
  one wheel frontend (`build`, `pip`, or `uv`), plus host `cmake`, a C++20
  compiler, and an installed Aurora HIP SDK (`--prefix`).
- **Bundled shared libraries (`--bundle-libs`):** copies runtime
  `libaurora_*.so*` (and optional `liblily_ane.so*`) into the `torch-aurora`
  wheel so eager PyTorch operations resolve them via `$ORIGIN` without
  `LD_LIBRARY_PATH`.
- **Host HIPRTC JIT tools (never bundled in wheels):**
  `torch.compile(backend="aurora")` pointwise fusion invokes `hiprtc-compile`
  together with its sibling Python helpers (`hipvk.py`, `hip_clang_spv.py`,
  `hip_spv_ir.py`, `hip_spv_wmma.py`, `hip_spv_recursion.py`) and a host C++/Clang compiler.
  Even with `--bundle-libs` wheels, provide the matching SDK's `bin/`
  directory on `PATH`, pass `--sdk-prefix PATH` to `tools/compat_matrix.py`,
  or set `AURORA_HIP_PREFIX` / `AURORA_HIPRTC_COMPILER`.

## 3. Run the reproducible local Aurora two-version gate

Run [tools/compat_matrix.py](../tools/compat_matrix.py) on an Aurora device.
Supply two clean Python environments with distinct PyTorch/Transformers
versions and matching wheel directories. The runner stages each install in a
temporary directory and removes it on exit; it never installs into the
supplied environments.

1. In each environment, install PyTorch, Transformers, PEFT, safetensors,
   NumPy, `kernels`, `pip`, and `pytest` (plus `setuptools>=70.1` or
   `setuptools>=68` + `wheel` if using `--build-wheels`). Leave both
   `torch-aurora` and `aurora-training` uninstalled.
2. [Build both wheels](../packaging/build-torch-aurora-wheel.sh) separately
   for each environment (the native wheel must match each environment's
   Python and PyTorch ABI; use a separate output directory per build), or
   pass `--build-wheels` to let `tools/compat_matrix.py` build them into
   isolated output directories.
3. From the repository root, run the two-version gate with prebuilt wheels:

```sh
python3 tools/compat_matrix.py \
  --min-cells 2 --require-distinct-versions \
  --sdk-prefix /path/to/aurora-hip-prefix \
  --cell /envs/pt215-hf525/bin/python=wheels/pt215 \
  --cell /envs/pt216-hf527/bin/python=wheels/pt216 \
  --json compat-report.json
```

Or build fresh wheels and run the full two-version gate in one command:

```sh
python3 tools/compat_matrix.py \
  --min-cells 2 --require-distinct-versions \
  --build-wheels --bundle-libs \
  --sdk-prefix /path/to/aurora-hip-prefix \
  --cell /envs/pt215-hf525/bin/python=wheels/pt215 \
  --cell /envs/pt216-hf527/bin/python=wheels/pt216 \
  --json compat-report.json
```

Pass `--no-compiler-tests` only when intentionally running an eager-only
check without host HIPRTC JIT tools.

## 4. What each local gate cell checks

Before staging, each wheel directory is checked with
[packaging/check_wheels.py](../packaging/check_wheels.py) and `pip check`
validates staged package metadata dependencies. Each cell runs twice by
default (`--modes backend-only paired`):

- **`backend-only`** (only `torch-aurora` staged):
  - Autoloads via `torch.backends` without training hooks or eager
    `transformers` imports and runs strict-mode backward
    (`test_training_package.py -k standalone`).
  - Runs the standalone compiler suite: `test_compiler_ops.py`, `test_operator_contract.py`,
    `test_replay_ownership.py`, `test_jit_plan.py`,
    `test_compile_rms.py`, `test_compile_ce.py`, `test_compile_sdpa.py`,
    `test_compile_transformer.py`, and `test_wave3_compile.py` (FakeTensor
    and `opcheck`, RMSNorm, cross-entropy, Flash/math SDPA, full decoder
    training with HIP graph capture, Dynamo native boundaries, and FP16
    rounding).
- **`paired`** (`torch-aurora` + `aurora-training` staged):
  - Loads the `torch_aurora.extensions.v1` entry point without eagerly
    importing `transformers`.
  - Exercises import order, opt-out, and legacy aliases
    (`test_training_package.py`), relocated FP8/ANE/HF patch APIs
    (`training/tests/test_model_patches.py`), automatic model/optimizer
    selection (`test_auto_training.py`), HF training policy
    (`test_hf_training_policy.py`), ModernBERT sliding-window attention
    (`test_window_attention.py`), and PEFT LoRA (`test_wave3_peft.py`).
  - Re-runs the full compiler suite in a fresh interpreter with
    `aurora-training` active to confirm training compiler hooks do not
    regress compilation.

The runner prints one JSON object per `(cell, mode)` row and writes the full
report to `--json` (recording Python/PyTorch/Transformers/PEFT/safetensors/
kernels/Aurora versions, GPU name, bundled-lib status, resolved
`hiprtc_compiler`, per-suite pass counts, and elapsed seconds). It exits
nonzero on invalid wheels, missing dependencies, missing hardware, missing
HIPRTC tools (unless `--no-compiler-tests`), duplicate framework versions
under `--require-distinct-versions`, test errors, or any skipped test.

A clean matrix covers these packaging, compiler, and training integration
workloads only. Run the full SDK and PyTorch test suites separately for
broader device, distributed, and benchmark coverage.
