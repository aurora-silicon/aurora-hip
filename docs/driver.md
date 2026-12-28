# Using hipcc

The Aurora driver translates `.hip` files through [hipvk](frontend.md) and
runs a host C++ compiler. It builds ordinary Linux programs with embedded
SPIR-V. The executable requires Vulkan and a compute-capable driver. The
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
runtime and Vulkan. Use `-lhipblas` at link time to select Aurora's BLAS
library. Ordinary compiler options such as `-I`, `-D`, `-g` and `-O2`
apply to host compilation. Shader translation happens before the C++
preprocessor. Keep kernel definitions in `.hip` files and host-only code
in ordinary C++ files. Use separate compile steps for sources with
conflicting local header names.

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

The driver recognizes file extensions and common host options. AMD GPU
target flags, explicit `-x` language selection, device linking and
compiling from stdin are unsupported. Temporary C++ files disappear
after each call, so compiler-generated dependency files may refer to
paths that no longer exist. For build systems that need persistent
generated sources, invoke `hipvk.py` directly.

Run `python3 tests/test_driver.py build` for the end-to-end driver test.
Append an installed `hipcc` path to exercise a staged installation.
