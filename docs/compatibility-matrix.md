# Checking PyTorch and Transformers compatibility

Run [the matrix](../tools/compat_matrix.py) on an Aurora device. Supply one
clean Python environment and a matching wheel directory for each version
pair. The runner stages each install in a temporary directory and removes
it on exit. It never installs into the supplied environments.

1. Install PyTorch, Transformers, PEFT, safetensors, NumPy, kernels, pip
   and pytest in each environment. Leave both Aurora packages uninstalled.
2. [Build both wheels](../packaging/build-torch-aurora-wheel.sh) separately
   for each environment. The native wheel must match the Python and PyTorch
   ABI. Use a separate output directory for each build, even when the file
   names match. Provide the matching SDK and its HIPRTC tools on the host.
3. From the repository root, run the following command with your paths.

```sh
python3 tools/compat_matrix.py \
  --cell /envs/pt215-hf525/bin/python=wheels/pt215 \
  --cell /envs/pt216-hf527/bin/python=wheels/pt216 \
  --json compat-report.json
```

Each cell runs twice. The backend-only install must autoload without
training hooks and run backward in strict mode. The paired install must
load the training entry point without eagerly importing Transformers.
It exercises import order, opt-out, legacy aliases, automatic model
selection, HF training policy, ModernBERT and PEFT.

The runner reports the installed versions and pass count for each mode.
It exits nonzero on missing dependencies, missing hardware, errors or
skipped checks. A clean matrix covers these workloads only. Run the full
test suite separately for broader device and compiler coverage.
