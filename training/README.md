# Aurora Training

Aurora Training provides automatic model and optimizer selection, Hugging Face
integration, QLoRA and 8-bit AdamW. It ships as the pure Python distribution
`aurora-training` in the same repository as the native `torch-aurora` backend.

## Install

Follow the [build instructions](../docs/training-stack.md#build--install) to
build both wheels. With PyTorch and the model's dependencies already installed,
run this from the repository root in a fresh Python environment.

```sh
python -m pip install --no-deps dist/torch_aurora-*.whl dist/aurora_training-*.whl
```

For a backend-only installation, install just the native wheel. Adding the
training wheel later enables automatic selection on the next Python startup.
The first split release pairs `aurora-training` 0.1.0 with `torch-aurora` 0.2.x.
Upgrade both wheels together from the combined backend version 0.1.0. Restart running interpreters after installing or removing either wheel.

## Use

With both wheels installed, ordinary PyTorch code can use the default training
optimizations. Move the model before creating the optimizer.

```python
import torch

model = torch.nn.Linear(128, 64).to("aurora")
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
x = torch.randn(8, 128, device="aurora")
model(x).square().mean().backward()
optimizer.step()
```

For explicit model changes, use `aurora_training.patch_hf(model)` and
`aurora_training.unpatch_hf(model)`. Existing calls through `torch_aurora`
continue to work when both wheels are installed. Set
`TORCH_AURORA_AUTO_TRAINING=0` before importing PyTorch to disable automatic
training hooks while keeping the explicit APIs available.

## What runs where

| Workload | Selection | Details |
| --- | --- | --- |
| Dense transformers | Automatic for matching RMSNorm and SwiGLU implementations | [Eager training](../docs/training-stack.md#automatic-eager-training) |
| ModernBERT local attention | Automatic on eligible default models | [Sliding windows and fallback conditions](../docs/training-stack.md#modernbert-sliding-window-training) |
| QLoRA fine-tuning | Explicit quantization and adapter settings | [Training example](../examples/train_70b_qlora_aurora.py) |
| 8-bit optimizer state | Explicit `aurora_training.AdamW8bit` | [Training stack](../docs/training-stack.md) |

Graph replay, optimizer state precision and changes to parameter layout remain
caller choices. See the [training benchmarks](../docs/training-stack.md) for
workload-specific settings. The supported model patterns and actual kernel
availability depend on the installed backend and GPU.

## Development

Keep model-specific code in this package. Implement reusable tensor operations
and autograd bindings in [torch-aurora](../torch_aurora), and GPU primitives in
the native SDK. Only the backend registers a PyTorch device. The HIP runtime
has no Python or Transformers dependency.

With both wheels installed and the test dependencies available, run from the
repository root on an Aurora device.

```sh
python -m pytest -q torch_aurora/tests/test_training_package.py \
  torch_aurora/tests/test_auto_training.py torch_aurora/tests/test_window_attention.py
```
