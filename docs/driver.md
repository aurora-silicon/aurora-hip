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
and `-O2` apply to host compilation. Use `--hip-preprocess` to
expand headers before translation. A macro option also selects this mode.
Use separate compile steps for sources with conflicting local header names.

## Library selection

| Link flag | Aurora implementation |
| --- | --- |
| `-lhipblas`, `-lrocblas`, `-lcublas` | `libaurora_hipblas` |
| `-lhipsolver`, `-lcusolver` | `libaurora_hipsolver` |
| `-lhipfft`, `-lrocfft`, `-lcufft` | `libaurora_hipfft` |
| `-lhiprand`, `-lcurand` | `libaurora_hiprand` |
| `-lhipsparse`, `-lcusparse` | `libaurora_hipsparse` |
| `-lMIOpen`, `-lmiopen` | `libaurora_miopen` |
| `-lrocprim`, `-lhipcub` | `libaurora_rocprim` |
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
shows a triple-chevron launch on a named stream. The [cuBLAS client](../tests/cublas.cu)
forms a Gram matrix with `cublasSgemm` and scales its columns in place
with `cublasSdgmm`. It then applies a triangular matrix in place using
`cublasStrmm` and recovers the scaled matrix with `cublasStrsm`.
The vector forms `cublasStrmv` and `cublasStrsv` apply the same operation
to a reversed row using a negative increment. The `cublasSgbmv` call
uses the packed lower band of a matrix to compute a transposed product.
The complex case uses `cublasCgemv` with a conjugate transpose and
checks rank-one updates with `cublasCgeru` and `cublasCgerc`. The
`cublasCher` check verifies the updated Hermitian diagonal is real.
It then applies the updated matrix with `cublasChemv` and checks the
complex result with a nonzero output coefficient.
The CUDA runtime header also exposes device-ID forms of `cudaMemAdvise`
and `cudaMemPrefetchAsync` with the [managed range queries](runtime.md#managed-placement-and-access-hints).
Include `<cuComplex.h>` directly for `cuComplex` and `cuFloatComplex` in
host and device code. The [CUDA client](../tests/cuda.cu) uses conjugation,
division and multiply-add on a stream. These helpers share the FP32
[HIP arithmetic](frontend.md#fp32-complex-numbers) implementation and its
numerical limitations.
The client also checks `cublasSsbmv` with the reflected triangle and
`cublasStbmv` and `cublasStbsv` with the original lower band.
The packed symmetric operations `cublasSspmv` and `cublasSspr` read
and update a single column-packed triangle. `cublasSspr2` adds the
symmetric outer products of two input vectors. The triangular operations
`cublasStpmv` and `cublasStpsv` multiply and solve in place using packed
storage.
The [CUDA test](../tests/cuda.cu) creates and selects a private memory
pool, uses `cudaMallocAsync` and `cudaFreeAsync`, then trims and destroys
the pool.
The CUDA client checks `cudaStreamGetCaptureInfo_v2`, updates the next
dependencies with `cudaStreamUpdateCaptureDependencies` and replays its
captured kernel through an embedded graph. `cudaGraphChildGraphNodeGetGraph`
returns the borrowed graph after the original capture is destroyed.
CUDA captures can also be inspected with `cudaGraphDebugDotPrint`.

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
Joined forms like `-xhip` also work. Use `-` once with an explicit language
to read standard input. Offline `--genco -` assumes HIP. Quoted includes
in standard input resolve relative to the working directory.

```sh
tools/hipcc -x hip - -o build/add < examples/vector_add.hip
printf '%s\n' '-O2 examples/vector_add.hip -o "build/vector add"' > build/add.rsp
tools/hipcc @build/add.rsp
```

Response files accept shell-style quotes and backslash escapes. They may
include other response files up to 32 levels deep. All paths resolve
from the invocation directory. No shell commands or variable substitutions
run during expansion.

Use `-E` to inspect expanded source and `-M` or `-MM` to scan dependencies
without translating or compiling device code. The host preprocessor reads
the original source with the corresponding runtime header. Use separate
invocations for HIP and CUDA so that forced includes stay language-specific.

```sh
tools/hipcc -MM -MF build/add.d -MT build/add.o examples/vector_add.hip
```

Use `-MD` or `-MMD` to record dependencies as part of a single-source
HIP or CUDA compilation. This enables preprocessing. The dependency rule
refers to the original input and its included headers. Use `-MF` for the
dependency path, `-MT` for literal targets, `-MQ` for Make-quoted targets
and `-MP` for phony header targets. A failed compiler invocation preserves
the last successful dependency file. Host-only `.hip` files also work.

```sh
tools/hipcc -MMD -MP -MF build/rms.d -c -x hip -DROW_THREADS=64 examples/rmsnorm.cpp -o build/rms.o
tools/hipcc build/rms.o -o build/rms
```

For persistent generated sources, invoke `hipvk.py` directly.
AMD GPU target flags and device linking are unsupported.

Run `python3 tests/test_driver.py build` for the end-to-end driver test.
Append an installed `hipcc` path to exercise a staged installation.

## Offline module compilation

Use `tools/hipcc --genco examples/vector_add.hip -o build/add.bundle` to
compile a single source file into an Aurora module without a host C++
build. This mode requires an input and an explicit output path. The
generated image contains device kernels and argument metadata. Load it
with `hipModuleLoad` and select `add` via `hipModuleGetFunction`. The
target needs only the Aurora runtime and Vulkan. Rebuild modules before
using a runtime older than their image version.

## Device macros and included kernels

Pass `--hip-preprocess` to expand the translation unit with the host C++
preprocessor before kernel translation. The driver also selects this path
when given `-D`, `-U`, `-include` or `-imacros`, and for HIP sources
with direct preprocessor tests of `__HIP` macros. Both joined and separate
macro definitions work.

HIP inputs define `__HIPCC__`, `__HIP__` and `__HIP_PLATFORM_AURORA__`
as 1. The driver leaves `__HIP_PLATFORM_AMD__` and
`__HIP_DEVICE_COMPILE__` undefined. A [guarded client](../tests/compiler_guard.hip)
selects a HIP kernel and identifies its platform on both Aurora and AMD.
For a condition inside an included file that selects device code, request
preprocessing explicitly.

```sh
tools/hipcc -I kernels -DTILE=64 main.hip -o build/app
tools/hipcc --genco -I kernels -DTILE=64 main.hip -o build/app.bundle
```

This supports conditional compilation, function macros, and device helpers
and kernels in headers. The selected preprocessor sees the host's target
and a single set of definitions for both host and device. There is no
separate AMD device pass. After expansion, all ordinary kernel language
restrictions still apply. Preprocessing a large host include tree adds
translation cost. The driver uses a temporary `.ii` file to prevent the
host compiler from expanding the output a second time. Compiler diagnostics
can refer to expanded source lines. For dependency generation, run `hipcc -MM` with the same definitions and includes.

[The RMSNorm client](../examples/rmsnorm.cpp) uses an
[included kernel](../examples/rmsnorm_kernel.h) with a compile-time
workgroup size. It normalizes 23 rows at widths 1, 29, 1025 and 4096
and compares every output to a double-precision host computation.
Rows of zeros and tiny values exercise epsilon handling.

```sh
tools/hipcc -x hip -DROW_THREADS=128 examples/rmsnorm.cpp -o build/rmsnorm
build/rmsnorm
```

## Independent AMD compiler check

On a development host with a supported AMD GPU and an existing ROCm SDK,
enable an optional comparison against AMD's own HIP compiler. Point the
cache entry to the SDK executable using an absolute path. Set
`AURORA_ROCM_ARCH` only if the compiler needs a target override.

```sh
cmake -S . -B build -DAURORA_ROCM_HIPCC=/opt/rocm/bin/hipcc
ctest --test-dir build -R '^native_hip$' --output-on-failure
```

This test compiles and runs the vector addition, attention, vector
component, integer product, block vote, packed half, BF16, private array and kernel
template clients without any Aurora headers or libraries. It also runs
the HIPRTC name expression client against AMD's runtime compiler.
The remaining library clients in the syntax-only list skip execution
because their negative cases exercise Aurora-specific argument checks.
The Apple GPU runtime has no ROCm SDK dependency.

The interval client combines rocPRIM run-length encoding with a scan
and a HIP block vote. PageRank links hipSOLVER for pivoted LU and ridge
regression links hipBLAS and hipSOLVER for Cholesky. The least-squares
client uses both libraries for QR, a symmetric rank-k update and a
triangular solve.
The native test also links the classifier against AMD hipBLAS and the
captured attention graph against AMD hipBLAS and MIOpen. Both clients
check results against double-precision CPU calculations. Their native
execution requires those libraries and a GPU supported by the installed
ROCm stack. The test directs runtime caches to a temporary directory.

## Packing ARM64 correctness tests

Start with a static Linux AArch64 cross-build with testing enabled and
an ARM64 Vulkan loader for linking. The host build needs Triton enabled.
Build both trees, then generate the three Triton images and package the
target executables on the build host.

```sh
ctest --test-dir build-shared -R '_load$' --output-on-failure
AURORA_HIP_VALIDATE_CLANG=1 tools/portable-suite build-arm build-shared
```

[The packer](../tools/portable-suite) reads the executable list generated
by CMake, builds a platform guard, five CUDA library probes and three RMSNorm variants with
`CXX` (default `aarch64-linux-gnu-g++`), and compiles the HIPRTC fixture.
It requires `spirv-val` and checks every module and the ELF architecture
of each executable. Use a fresh build or rebuild all targets after source
changes. The tool does not check build freshness.

The resulting `build-arm/suite.tar` contains a shell runner, checksums,
executables and module images. Extract a trusted archive in an empty
temporary directory on an authorized ARM64 test machine. Run `./run`
there and remove the directory afterwards. The runner requires GNU
`sha256sum` and `timeout`. It fails on any nonzero status, including
unsupported features. Its checksums detect accidental file changes.
It also disables vote, ballot, FP16, shuffle and memory budget reporting
individually to exercise the corresponding fallback paths.
Pass `--live-rtc` to also package the translator and three HIPRTC clients.
The target needs Python 3, c++ and glslc on PATH. The runner compiles
the module fixture locally in addition to loading the bundled image,
then checks virtual headers and runtime template name resolution.

The [spectral example](../examples/spectral.cpp) uses AMD hipFFT and
hipBLAS to check batched 2D real transforms and complex products.
The native [Poisson solver](../examples/poisson.cpp) requires hipSPARSE
and hipBLAS. It solves a 29 × 23 finite-difference problem by conjugate
gradients. The CPU constructs the right hand side from a known smooth
solution and independently recomputes the final residual in double
precision. The code queries SpMV workspace size and passes a null pointer
when zero bytes are required. This matters on AMD ROCm.

The driver tests compile the kernel template client with
`--hip-preprocess` and run the solver, diffusion and attention graph
through the build-tree and temporary package drivers. To run those
examples directly from a configured build, use the public library names.

```sh
tools/hipcc examples/poisson.cpp -lhipsparse -lhipblas -o build/cg
tools/hipcc examples/pagerank.cpp -lhipsolver -o build/ranking
tools/hipcc examples/intervals.hip -lrocprim -o build/trace
tools/hipcc examples/diffusion.cpp -lhipsparse -o build/ring
tools/hipcc examples/attention_graph.cpp -lhipblas -lMIOpen -o build/heads
```

## CMake objects with transitive headers

Use `aurora_hip_object` from the AuroraHIP package for a device source
that includes kernels or depends on macro options. It invokes the driver
with the configured C++ compiler and records included headers using
CMake's `DEPFILE` support. Pass compilation options after the input file.
Resolve user include directories explicitly because the command runs in
the build directory. Options on a consuming target only apply to that
target's own sources.

```cmake
find_package(AuroraHIP CONFIG REQUIRED)
aurora_hip_object(generated/tile.o tile.hip -DLANES=32 -I "${CMAKE_CURRENT_SOURCE_DIR}/include")
add_executable(tile generated/tile.o)
set_target_properties(tile PROPERTIES LINKER_LANGUAGE CXX)
target_link_libraries(tile PRIVATE AuroraHIP::runtime)
```

Choose a different object path per configuration when compile options
differ. For a standalone source without preprocessing, the existing
`aurora_hip_source(add.cpp add.hip)` generates C++ for the consuming
target to compile.

## ROCm library clients

The driver maps `-lrocblas`, `-lrocfft`, `-lrocsparse`, `-lrocrand` and `-lrocsolver` to Aurora’s library
implementations. Use the same source files with AMD hipcc to compare
the supported APIs. The optional native test links each program to
the corresponding AMD library without adding Aurora include paths.

```sh
tools/hipcc examples/noise.cpp -lrocrand -o build/noise
tools/hipcc examples/token_norm.cpp -lMIOpen -o build/token_norm
tools/hipcc examples/restore.cpp -lrocsparse -lrocsolver -lrocblas -o build/restore
tools/hipcc examples/recommend.cpp -lhipsparse -o build/recommend
tools/hipcc examples/rocblas_covariance.cpp -lrocblas -o build/covariance
tools/hipcc examples/rocfft_volume.cpp -lrocfft -o build/impulses
tools/hipcc examples/register_volume.hip -lhipfft -lhipblas -o build/registration
```

For downstream C++ projects that already use ROCm CMake targets, set
`CMAKE_PREFIX_PATH` to `<prefix>/share/aurora-hip/rocm` in a fresh
build directory. This opt-in prefix provides `roc::rocblas`,
`roc::rocfft`, `roc::rocsparse`, `roc::rocrand` and `roc::rocsolver`. For example,

```cmake
find_package(rocsolver CONFIG REQUIRED)
find_package(rocsparse CONFIG REQUIRED)
add_executable(restore restore.cpp)
target_link_libraries(restore PRIVATE roc::rocsolver roc::rocsparse)
```

The solver target also links BLAS. These package files expose the
supported C++ headers and Aurora runtime dependencies. They do not
advertise an AMD SDK version or enable CMake's native HIP language.
Use one provider per build directory.
