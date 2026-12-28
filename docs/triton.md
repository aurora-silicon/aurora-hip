# Triton pointwise kernels

The experimental adapter accepts a Triton JIT function and an explicit
signature. It asks Triton for its typed intermediate representation,
translates supported instructions into an Aurora HIP kernel and compiles
the result to SPIR-V. One program maps to one Vulkan workgroup, with one
invocation per vector element. There is no AMD or NVIDIA driver dependency.

Use an environment with Triton 3.8 and NumPy. The adapter consumes internal
compiler APIs and may require changes for other Triton releases. Build
the shared runtime first.

```sh
cmake -S . -B build-shared -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-shared --parallel 3
export PYTHONPATH="$PWD/python"
python3 examples/triton_add.py
python3 tests/test_triton.py
```

## Half-precision arrays

Use `*fp16` for a NumPy `float16` buffer. Scalar parameters still use
`fp32`, `i32` or `u32`. The following kernel works on a masked final
block and stores an FP16 result after computing in FP32.

```python
import numpy as np
import triton
import triton.language as tl
from aurora_triton import Kernel, has_half

@triton.jit
def scale(x, alpha, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(x + i, i < n, other=0.0)
    tl.store(x + i, (a.to(tl.float32) * alpha).to(tl.float16), i < n)

if not has_half():
    raise RuntimeError("FP16 requires Vulkan half storage and arithmetic")
x = np.arange(129, dtype=np.float16)
signature = dict(x="*fp16", alpha="fp32", n="i32", BLOCK="constexpr")
with Kernel(scale, signature, {"BLOCK": 64}) as kernel:
    kernel.run(triton.cdiv(x.size, 64), x, 2.5, x.size)
```

Triton's `arith.extf` widens FP16 to FP32. Its `arith.truncf` narrows
FP32 to FP16 using round-to-nearest, ties-to-even. For an FP16 arithmetic
result the adapter widens the operands, computes in FP32 and rounds back
to FP16 before any subsequent operation. This retains intermediate rounding
even when the final output is FP32. The runtime rejects unsupported FP16
launches. It does not substitute a CPU implementation.

[The integration tests](../tests/test_triton.py) check masked FP16 loads
and stores, odd array sizes, mixed FP32 and FP16 expressions and exact
halfway values against NumPy. Only GPU half-precision checks are skipped
when `auroraHasHalf()` is false.

## Running on another machine

The [example](../examples/triton_add.py) can emit a module on the compiler
host without loading a Vulkan driver. Copy the module to a machine with a
native build of [triton_module](../examples/triton_module.cpp).

```sh
python3 examples/triton_add.py --export build-shared/triton-add.bundle
build-shared/triton_module build-shared/triton-add.bundle
```

The native client only needs the Vulkan runtime and the module. Its
argument layout and block size are specific to this example. It checks
4,099 sums and verifies that the masked final workgroup leaves a guard
element untouched.

## Limits

Use `aurora_triton.Kernel` explicitly. The adapter does not install a
Triton driver or replace the default `kernel[grid]` launcher. The adapter
supports one-dimensional masked FP16 and FP32 pointwise arithmetic and a
subset of 32-bit integer operations. Reductions,
matrix operations, shared memory, arbitrary control flow and general
Triton programs are outside that subset.

Use one writable, contiguous NumPy array per pointer and a one-dimensional
grid. The caller is responsible for indexing and mask bounds. The Python
launcher copies all arrays in and out for each call, shares identical
array views, and rejects partial overlaps. Use the kernel as a context
manager to release its module. Do not pass untrusted code or images.
