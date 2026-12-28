# Using hipcc

The Aurora driver translates `.hip` and `.cu` files through
[hipvk](frontend.md) and runs a host C++ compiler. It builds ordinary
Linux programs with embedded SPIR-V. The executable requires Vulkan and a compute-capable driver. The
build host also needs Python 3, `glslc`, a C++17 compiler and Vulkan
development files.

From the project root, with the CMake libraries already built in `build/`,
compile and run an example with

```sh
tools/hipcc -O2 examples/vector_add.hip -o build/my_add
build/my_add
```

For a separate compile and link, or to call the hipBLAS subset, use

```sh
tools/hipcc -c tests/reduce.hip -o build/my_reduce.o
tools/hipcc build/my_reduce.o -o build/my_reduce
tools/hipcc tests/blas.cpp -lhipblas -o build/my_blas
```

The driver adds the Aurora header directory, C++17, the Aurora HIP
runtime and Vulkan. Ordinary compiler options such as `-I`, `-D`, `-g`
and `-O2` apply to host compilation. Shader translation happens before
the C++ preprocessor. Keep kernel definitions in `.hip` or `.cu` files.
Use separate compile steps for sources with conflicting local header names.

## Library selection

| Link flag | Aurora implementation |
| --- | --- |
| `-lhipblas`, `-lcublas` | `libaurora_hipblas` |
| `-lhipfft`, `-lcufft` | `libaurora_hipfft` |
| `-lhiprand`, `-lcurand` | `libaurora_hiprand` |
| `-lhipsparse`, `-lcusparse` | `libaurora_hipsparse` |
| `-lhiprtc`, `-lamdhip64`, `-lcudart` | Already included in `libaurora_hip` |

Combine these flags as needed. The driver resolves both `-lhipfft` and
`-l hipfft`, removes duplicate requests and links the runtime last. It
prefers static archives when both formats exist. For shared libraries
it adds the selected directory to the executable's runtime search path.
Applications that call `hiprtcCompileProgram` also need `hiprtc-compile`
and `glslc` on PATH at run time. Alternatively, set
`AURORA_HIPRTC_COMPILER` to the absolute path of `hiprtc-compile`.

## CUDA source subset

```sh
tools/hipcc tests/cuda.cu -o build/my_cuda
tools/hipcc tests/cublas.cu -lcublas -o build/my_cublas
tools/hipcc tests/cufft.cu -lcufft -o build/my_cufft
build/my_cuda
```

For `.cu` files the driver includes [cuda_runtime.h](../include/cuda_runtime.h)
automatically. Host-only files are accepted too. The header aliases
common device queries, memory operations, streams, events, error codes
and synchronization calls to Aurora HIP. The [CUDA test](../tests/cuda.cu)
shows a triple-chevron launch on a named stream.

The same kernel subset and execution limits apply to both file types.
Device properties expose the fields implemented by Aurora. Diagnostic
strings use HIP names. This source interface cannot load CUDA binaries,
PTX or NVIDIA libraries. Avoid NVCC flags, CUDA-specific intrinsics and
preprocessor logic that depends on NVIDIA architecture macros.

## Layout and configuration

- `tools/hipcc` looks for libraries in the repository's `build/` directory.
  Set `AURORA_HIP_BUILD_DIR` to the directory containing the libraries if
  the build has a different location. Compilation with `-c` only needs
  headers and tools.
- After `cmake --install build --prefix "$HOME/.local"`, use
  `"$HOME/.local/bin/hipcc"`. The installed driver finds `hipvk.py` beside
  it and uses `include/` and `lib/` under the same prefix. Unset
  `AURORA_HIP_BUILD_DIR` to use the installed libraries.
- Set `CXX` to choose the host compiler. It defaults to `c++`. A compiler
  wrapper such as `CXX="ccache clang++"` works too. The driver invokes
  the compiler without a shell.
- Use `--help` for a summary and `--version` to identify this driver.
  Use an explicit path if AMD's hipcc is also installed.

The driver recognizes file extensions and common host options. Select
`-x hip`, `-x cuda` or `-x c++` for subsequent files regardless of their
extension. Use `-x none` before object files to resume suffix detection.
Joined forms like `-xhip` also work. AMD GPU target flags, device linking and
compiling from stdin are unsupported. Temporary C++ files disappear
after each call, so compiler-generated dependency files may refer to
paths that no longer exist. For build systems that need persistent
generated sources, invoke `hipvk.py` directly.

Run `python3 tests/test_driver.py build` for the end-to-end driver test.
Append an installed `hipcc` path to exercise a staged installation.

## Offline module compilation

Use `tools/hipcc --genco examples/vector_add.hip -o build/add.bundle` to
compile a single source file into an Aurora module without a host C++
build. This mode accepts the input and an explicit output path. The
generated image contains device kernels and argument metadata. Load it
with `hipModuleLoad` and select `add` via `hipModuleGetFunction`. The
target needs only the Aurora runtime and Vulkan. Rebuild modules before
using a runtime older than their image version.
