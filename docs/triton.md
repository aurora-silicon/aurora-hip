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
Triton driver or replace the default `kernel[grid]` launcher. The initial
target is one-dimensional masked FP32 pointwise arithmetic. Reductions,
matrix operations, shared memory, arbitrary control flow and general
Triton programs are outside that subset.

Use one writable, contiguous NumPy array per pointer and a one-dimensional
grid. The caller is responsible for indexing and mask bounds. The Python
launcher copies all arrays in and out for each call, shares identical
array views, and rejects partial overlaps. Use the kernel as a context
manager to release its module. Do not pass untrusted code or images.
