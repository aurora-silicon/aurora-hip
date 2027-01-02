#!/usr/bin/env bash
# Build, stage, and validate Aurora PyTorch Python wheels against an installed
# Aurora HIP SDK prefix without dirtying the source tree.
#
# By default this builds both monorepo distributions:
#   1. torch-aurora    (native platform/ABI-tagged PrivateUse1 backend wheel
#                       with [project.entry-points."torch.backends"] autoload
#                       and clean ELF RUNPATH entries so `import torch` resolves
#                       libaurora_*.so without LD_LIBRARY_PATH)
#   2. aurora-training (pure-Python wheel depending on compatible torch-aurora,
#                       providing the `hf` extra, public training APIs, and the
#                       [project.entry-points."torch_aurora.extensions.v1"]
#                       hook without registering a PyTorch backend entry point)
#
# Pass --backend-only to build only the standalone native torch-aurora wheel.
#
# Packaging vs. runtime JIT dependencies:
#   - Wheel build: cmake, C++20 compiler, installed Aurora HIP SDK (--prefix),
#     and in --python: torch>=2.5, setuptools>=70.1 (or setuptools>=68 + wheel),
#     plus one wheel frontend (python-build, pip, or uv).
#   - Runtime shared libs: --bundle-libs copies libaurora_*.so* (and optional
#     liblily_ane.so*) into torch-aurora so eager ops run without external
#     LD_LIBRARY_PATH entries.
#   - Runtime HIPRTC JIT: torch.compile(backend="aurora") pointwise fusion
#     invokes host hiprtc-compile alongside its Python helpers (hipvk.py,
#     hip_clang_spv.py, ...) and a C++/Clang compiler. These host compiler tools
#     are never bundled in Python wheels; keep <prefix>/bin on PATH or set
#     AURORA_HIP_PREFIX / AURORA_HIPRTC_COMPILER at runtime.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TORCH_AURORA_SRC="${REPO_ROOT}/torch_aurora"
AURORA_TRAINING_SRC="${REPO_ROOT}/training"
SETUP_HELPER="${SCRIPT_DIR}/torch_aurora_setup.py"
WHEEL_CHECKER="${SCRIPT_DIR}/check_wheels.py"

AURORA_HIP_PREFIX="${AURORA_HIP_PREFIX:-/usr}"
PYTHON_BIN="${PYTHON:-python3}"
OUT_DIR="${REPO_ROOT}/dist"
BUILD_DIR=""
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"
BUNDLE_LIBS=0
BACKEND_ONLY=0

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Build wheels for torch-aurora (native PyTorch PrivateUse1 backend with
torch.autoload) and aurora-training (pure-Python training package).

Options:
  --prefix PATH       Installed Aurora HIP prefix (default: \$AURORA_HIP_PREFIX or /usr)
  --python PATH       Python interpreter with PyTorch installed (default: \$PYTHON or python3)
  --out-dir PATH      Directory to write wheels (default: <repo>/dist)
  --build-dir PATH    Persistent CMake build directory (default: temporary dir, auto-cleaned)
  --jobs N            Parallel build jobs (default: nproc)
  --bundle-libs       Copy runtime libaurora_*.so* (and optional liblily_ane.so*) into
                      torch-aurora alongside _C*.so (uses \$ORIGIN RPATH; does not bundle
                      host hiprtc-compile / HIPRTC JIT tools)
  --backend-only      Build, stage, and validate only the native torch-aurora wheel
                      (configures CMake with -DAURORA_BUILD_TRAINING_PACKAGE=OFF)
  -h, --help          Show this help message

Dependencies:
  Build-time: cmake, C++20 compiler, Aurora HIP SDK (--prefix), and in --python:
              torch>=2.5, setuptools>=70.1 (or setuptools>=68 + wheel), and one of
              python-build, pip, or uv.
  JIT runtime: torch.compile(backend="aurora") pointwise fusion requires host
               hiprtc-compile and its sibling Python helpers (on PATH, under
               AURORA_HIP_PREFIX/bin, or via AURORA_HIPRTC_COMPILER).
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prefix)
      [[ $# -ge 2 ]] || { echo "error: --prefix requires a value" >&2; exit 2; }
      AURORA_HIP_PREFIX="$2"
      shift 2
      ;;
    --python)
      [[ $# -ge 2 ]] || { echo "error: --python requires a value" >&2; exit 2; }
      PYTHON_BIN="$2"
      shift 2
      ;;
    --out-dir)
      [[ $# -ge 2 ]] || { echo "error: --out-dir requires a value" >&2; exit 2; }
      OUT_DIR="$2"
      shift 2
      ;;
    --build-dir)
      [[ $# -ge 2 ]] || { echo "error: --build-dir requires a value" >&2; exit 2; }
      BUILD_DIR="$2"
      shift 2
      ;;
    --jobs|-j)
      [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }
      JOBS="$2"
      shift 2
      ;;
    --bundle-libs)
      BUNDLE_LIBS=1
      shift
      ;;
    --backend-only)
      BACKEND_ONLY=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

AURORA_HIP_PREFIX="$(cd "${AURORA_HIP_PREFIX}" && pwd)"
PYTHON_BIN="$(command -v "${PYTHON_BIN}")"
mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"

if [[ ! -f "${TORCH_AURORA_SRC}/CMakeLists.txt" \
   || ! -f "${TORCH_AURORA_SRC}/pyproject.toml" \
   || ! -f "${TORCH_AURORA_SRC}/torch_aurora/__init__.py" ]]; then
  echo "error: torch_aurora sources not found under ${TORCH_AURORA_SRC}" >&2
  exit 1
fi

if [[ "${BACKEND_ONLY}" -eq 0 ]]; then
  if [[ ! -f "${AURORA_TRAINING_SRC}/pyproject.toml" \
     || ! -f "${AURORA_TRAINING_SRC}/aurora_training/__init__.py" ]]; then
    echo "error: aurora_training sources not found under ${AURORA_TRAINING_SRC}" >&2
    echo "       Pass --backend-only to build only the native torch-aurora wheel." >&2
    exit 1
  fi
fi

if [[ ! -f "${SETUP_HELPER}" || ! -f "${WHEEL_CHECKER}" ]]; then
  echo "error: packaging helpers not found under ${SCRIPT_DIR}" >&2
  exit 1
fi

if [[ ! -f "${AURORA_HIP_PREFIX}/lib/cmake/AuroraHIP/AuroraHIPConfig.cmake" ]]; then
  echo "error: AuroraHIP CMake package not found at ${AURORA_HIP_PREFIX}/lib/cmake/AuroraHIP/AuroraHIPConfig.cmake" >&2
  echo "       Install aurora-hip first or pass --prefix PATH." >&2
  exit 1
fi

if [[ ! -x "${AURORA_HIP_PREFIX}/bin/hipcc" ]]; then
  echo "error: hipcc not found at ${AURORA_HIP_PREFIX}/bin/hipcc" >&2
  exit 1
fi

if [[ ! -x "${AURORA_HIP_PREFIX}/bin/hiprtc-compile" || ! -f "${AURORA_HIP_PREFIX}/bin/hipvk.py" ]]; then
  echo "warning: HIPRTC JIT tools (hiprtc-compile + hipvk.py) not found under ${AURORA_HIP_PREFIX}/bin." >&2
  echo "         Eager PyTorch ops will still build, but torch.compile(backend=\"aurora\") pointwise" >&2
  echo "         fusion requires hiprtc-compile and its helpers at runtime." >&2
fi

if ! "${PYTHON_BIN}" -I -c '
import setuptools
try:
    import setuptools.command.bdist_wheel
except ImportError:
    import wheel.bdist_wheel
' >/dev/null 2>&1; then
  echo "error: ${PYTHON_BIN} needs setuptools>=70.1 (or setuptools>=68 with wheel) to build wheels" >&2
  exit 1
fi

if ! "${PYTHON_BIN}" -I -c 'import build.__main__' >/dev/null 2>&1 \
   && ! "${PYTHON_BIN}" -I -m pip --version >/dev/null 2>&1 \
   && ! command -v uv >/dev/null 2>&1; then
  echo "error: need python-build, pip, or uv (plus setuptools) to assemble wheels" >&2
  exit 1
fi

TORCH_CMAKE_PREFIX="$("${PYTHON_BIN}" -c 'import torch; print(torch.utils.cmake_prefix_path)')"
if [[ -z "${TORCH_CMAKE_PREFIX}" ]]; then
  echo "error: failed to locate PyTorch CMake prefix via ${PYTHON_BIN}" >&2
  exit 1
fi

TORCH_CUDA_VER="$("${PYTHON_BIN}" -c 'import torch; print(torch.version.cuda or "")')"
if [[ -n "${TORCH_CUDA_VER}" && -z "${CUDA_TOOLKIT_ROOT_DIR:-}" ]] && ! command -v nvcc >/dev/null 2>&1; then
  echo "warning: ${PYTHON_BIN} has a CUDA-linked PyTorch wheel (CUDA ${TORCH_CUDA_VER}) without nvcc on PATH." >&2
  echo "         PyTorch's CMake package may require either CUDA toolkit headers or a CPU PyTorch wheel" >&2
  echo "         (e.g. 'pip install torch --index-url https://download.pytorch.org/whl/cpu')." >&2
fi

WORK_TMP="$(mktemp -d "${TMPDIR:-/tmp}/torch-aurora-wheel.XXXXXX")"
cleanup() {
  rm -rf "${WORK_TMP}"
}
trap cleanup EXIT

if [[ -z "${BUILD_DIR}" ]]; then
  CMAKE_BUILD_DIR="${WORK_TMP}/build"
else
  mkdir -p "${BUILD_DIR}"
  CMAKE_BUILD_DIR="$(cd "${BUILD_DIR}" && pwd)"
fi

build_wheel_from_stage() {
  local stage_dir="$1"
  local wheel_out_dir="$2"
  mkdir -p "${wheel_out_dir}"
  if "${PYTHON_BIN}" -I -c 'import build.__main__' >/dev/null 2>&1; then
    "${PYTHON_BIN}" -I -m build --wheel --no-isolation --outdir "${wheel_out_dir}" "${stage_dir}"
  elif "${PYTHON_BIN}" -I -m pip --version >/dev/null 2>&1; then
    "${PYTHON_BIN}" -I -m pip wheel --no-build-isolation --no-deps --wheel-dir "${wheel_out_dir}" "${stage_dir}"
  elif command -v uv >/dev/null 2>&1; then
    uv build --wheel --no-build-isolation --python "${PYTHON_BIN}" --out-dir "${wheel_out_dir}" "${stage_dir}"
  else
    echo "error: need python-build, pip, or uv (plus setuptools/wheel) to assemble the wheel" >&2
    exit 1
  fi
}

# Configure clean ELF RUNPATH on _C*.so:
# - $ORIGIN finds co-located/bundled libs (and works with --bundle-libs)
# - $ORIGIN/../torch/lib finds PyTorch shared libraries in the same site-packages
# - When AURORA_HIP_PREFIX is non-system (not /usr) and not bundling libs, include
#   ${AURORA_HIP_PREFIX}/lib so `import torch` works with zero LD_LIBRARY_PATH.
if [[ "${BUNDLE_LIBS}" -eq 1 || "${AURORA_HIP_PREFIX}" == "/usr" ]]; then
  CMAKE_RPATH='$ORIGIN;$ORIGIN/../torch/lib'
else
  CMAKE_RPATH="\$ORIGIN;\$ORIGIN/../torch/lib;${AURORA_HIP_PREFIX}/lib"
fi

CMAKE_GEN_ARGS=()
if command -v ninja >/dev/null 2>&1; then
  CMAKE_GEN_ARGS=(-G Ninja)
fi

CMAKE_BUILD_TRAINING_PACKAGE="ON"
if [[ "${BACKEND_ONLY}" -eq 1 ]]; then
  CMAKE_BUILD_TRAINING_PACKAGE="OFF"
fi

echo "==> Configuring torch_aurora against ${AURORA_HIP_PREFIX} (AURORA_BUILD_TRAINING_PACKAGE=${CMAKE_BUILD_TRAINING_PACKAGE})"
cmake -S "${TORCH_AURORA_SRC}" -B "${CMAKE_BUILD_DIR}" \
  "${CMAKE_GEN_ARGS[@]}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DAURORA_HIP_PREFIX="${AURORA_HIP_PREFIX}" \
  -DAURORA_BUILD_TRAINING_PACKAGE="${CMAKE_BUILD_TRAINING_PACKAGE}" \
  -DCMAKE_PREFIX_PATH="${TORCH_CMAKE_PREFIX}" \
  -DPython3_EXECUTABLE="${PYTHON_BIN}" \
  -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
  -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=OFF \
  -DCMAKE_INSTALL_RPATH="${CMAKE_RPATH}"

echo "==> Building torch_aurora extension (_C)"
cmake --build "${CMAKE_BUILD_DIR}" --parallel "${JOBS}"

shopt -s nullglob
EXT_SOS=("${CMAKE_BUILD_DIR}/torch_aurora"/_C*.so)
shopt -u nullglob
if [[ ${#EXT_SOS[@]} -eq 0 ]]; then
  echo "error: built _C*.so extension not found under ${CMAKE_BUILD_DIR}/torch_aurora" >&2
  exit 1
fi

STAGE_DIR="${WORK_TMP}/stage"
mkdir -p "${STAGE_DIR}/torch_aurora"
cp "${TORCH_AURORA_SRC}/pyproject.toml" "${STAGE_DIR}/"
cp "${TORCH_AURORA_SRC}/torch_aurora/"*.py "${STAGE_DIR}/torch_aurora/"
cp "${EXT_SOS[@]}" "${STAGE_DIR}/torch_aurora/"

if [[ "${BUNDLE_LIBS}" -eq 1 ]]; then
  echo "==> Bundling libaurora_*.so from ${AURORA_HIP_PREFIX}/lib into wheel"
  shopt -s nullglob
  AURORA_SOS=("${AURORA_HIP_PREFIX}/lib"/libaurora_*.so*)
  shopt -u nullglob
  if [[ ${#AURORA_SOS[@]} -eq 0 ]]; then
    echo "error: no libaurora_*.so found in ${AURORA_HIP_PREFIX}/lib" >&2
    exit 1
  fi
  cp -a "${AURORA_SOS[@]}" "${STAGE_DIR}/torch_aurora/"
  shopt -s nullglob
  LILY_ANE_SOS=("${AURORA_HIP_PREFIX}/lib"/liblily_ane.so*)
  shopt -u nullglob
  if [[ ${#LILY_ANE_SOS[@]} -gt 0 ]]; then
    echo "==> Bundling liblily_ane.so from ${AURORA_HIP_PREFIX}/lib into wheel"
    cp -a "${LILY_ANE_SOS[@]}" "${STAGE_DIR}/torch_aurora/"
  fi
fi

# Reuse the tracked staging setup shim so setuptools produces a platform/ABI-tagged
# binary wheel (Root-Is-Purelib: false) while keeping pyproject.toml metadata
# and [project.entry-points."torch.backends"] untouched.
cp "${SETUP_HELPER}" "${STAGE_DIR}/setup.py"


# Build both artifacts in isolation before copying anything to the output.
wheels="${WORK_TMP}/wheels"
build_wheel_from_stage "${STAGE_DIR}" "${wheels}"
if [[ "${BACKEND_ONLY}" -eq 0 ]]; then
  training_stage="${WORK_TMP}/training"
  mkdir -p "${training_stage}/aurora_training"
  cp "${AURORA_TRAINING_SRC}/"{pyproject.toml,README.md} "${training_stage}/"
  cp "${AURORA_TRAINING_SRC}/aurora_training/"*.py "${training_stage}/aurora_training/"
  build_wheel_from_stage "${training_stage}" "${wheels}"
fi

BUNDLED_POLICY="forbid"
if [[ "${BUNDLE_LIBS}" -eq 1 ]]; then
  BUNDLED_POLICY="require"
fi

echo "==> Verifying wheel boundaries, metadata, and entry points"
"${PYTHON_BIN}" -I "${WHEEL_CHECKER}" "${wheels}" "${BACKEND_ONLY}" --bundled-libs "${BUNDLED_POLICY}"

cp "${wheels}/"*.whl "${OUT_DIR}/"
echo "==> Wrote wheels to ${OUT_DIR}:"
for whl in "${wheels}/"*.whl; do
  echo "    ${OUT_DIR}/$(basename "${whl}")"
done
if [[ "${BUNDLE_LIBS}" -eq 1 ]]; then
  echo "==> Note: --bundle-libs packages runtime shared libraries only; keep ${AURORA_HIP_PREFIX}/bin on PATH (or set AURORA_HIP_PREFIX / AURORA_HIPRTC_COMPILER) for torch.compile HIPRTC JIT."
fi
if command -v readelf >/dev/null 2>&1; then
  echo "==> ELF RUNPATH on built _C extension:"
  readelf -d "${EXT_SOS[0]}" | grep -E 'RPATH|RUNPATH|NEEDED' || true
fi
