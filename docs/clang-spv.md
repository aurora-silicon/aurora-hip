# Clang HIP to Vulkan

`tools/hipcc --clang-spv` compiles HIP device code with Clang and embeds
Vulkan compute shaders in a C++17 host program. The default backend is
`hipvk`. Set `AURORA_HIP_CLANG_SPV=1` to select Clang for all HIP inputs in
a build. In this mode `.cu` files use Clang's HIP host stubs and an embedded
Aurora SPIR-V image. `--genco` still uses the offline module path.

## Standalone Linux toolchain

On aarch64 and x86_64 use the native host C++17 compiler, Vulkan SDK,
SPIRV-Tools and matching LLVM 23 tools. Install `clang++` with the AMDGPU
target, `llvm-dis`, `opt`, `libLLVM-23.so` or `libLLVM.so`, libclang and
the matching Python `clang.cindex` bindings. The Clang driver discovers
the host include paths. Both the bitcode compiler and libclang use
`-nogpuinc -nogpulib` and force-include the SDK's
`hip/aurora_device_runtime.h`. Neither HIPRTC nor the Clang backend needs
a ROCm installation, AMD GPU, device library or `llvm-link` by default.

The shader target defaults to Vulkan 1.2 and SPIR-V 1.5. The adapter
must support buffer device addresses and shader Int64, plus the scalar
and subgroup features used by the kernel. From the repository root, run

```sh
export ROCM_PATH=/nonexistent
cmake -S . -B build -DCMAKE_POSITION_INDEPENDENT_CODE=ON
cmake --build build --target aurora_hip aurora_hipblas
tools/hipcc --clang-spv -O3 -Iexamples -DNDEBUG examples/flash_attn2_fp16.hip -lhipblas -o build/flash16
build/flash16
AURORA_HIP_CLANG_SPV=1 tools/hipcc examples/babelstream.hip -o build/stream
build/stream
```

Set `AURORA_HIP_BUILD_DIR` if the libraries are outside `build/`. The driver
needs `hip_clang_spv.py` alongside `hipcc`. It forwards `-I`, `-D`, `-U`,
`-isystem`, `-include` and `-O` options to the device and host compilers.
The device pass defaults to `-O2`. At `-O0`
LLVM still inlines helpers and promotes stack variables before translation.

For CMake projects compiling HIP as C++, use `-x hip` before `.cc` or
`.cpp` inputs. Reset the language with `-x none` before passing objects
or archives. Translation units without kernels still compile and link.
In Clang mode the driver accepts and discards `--offload-arch=...`,
`--amdgpu-target=...`, `-fgpu-rdc`, `-fno-gpu-rdc` and `-mprintf-kind=...`.
These options do not enable relocatable device code, select a Vulkan
adapter or change device printing. The driver forwards `-std=`, `-fPIC` and
`-pthread` to both compilers. Use a PIC runtime when linking a shared
library with `-shared`. Dependency flags `-MD` and `-MMD` accept `-MT` and
`-MF` with a single device input. The Clang driver treats `-x cu`, `-x cuda` and
`.cu` inputs (including CMake's `-x c++ file.cu`) as HIP in BDA mode.
Compile one such input per command. The host stub uses the kernel's mangled
name to register its shader and argument layout. This path requires wave32
and uses the gfx1030 compiler profile for code selection, including on
devices with newer native instruction sets. A device with a different
default subgroup size must support requesting 32 lanes for compute.
Use the typed `.hip` path for mutable device globals.

### Isolated HIP SDK for llama.cpp

The compatibility packages are opt-in to avoid changing package discovery
on systems with other SDKs. From the Aurora HIP source directory, set
`work` to an absolute staging directory containing an upstream `llama.cpp`
checkout. For revision `fb89eb9`, the CLI depends on the server library,
so keep `LLAMA_BUILD_SERVER` enabled even when only building command-line
tools.

```sh
export ROCM_PATH="$work/aurora-sdk"
cmake -S . -B "$work/aurora-build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$ROCM_PATH" -DBUILD_SHARED_LIBS=ON \
  -DAURORA_HIP_INSTALL_COMPAT_PACKAGES=ON
cmake --build "$work/aurora-build" -j6 --target aurora_hip aurora_hipblas \
  aurora_hipsolver aurora_hipfft aurora_hiprand aurora_hipsparse aurora_rocprim aurora_miopen
cmake --install "$work/aurora-build"
export AURORA_HIP_CLANG_SPV=1
cmake -S "$work/llama.cpp" -B "$work/build-hip" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$ROCM_PATH/bin/hipcc" \
  -DCMAKE_PREFIX_PATH="$ROCM_PATH" -DGGML_HIP=ON -DGGML_HIP_GRAPHS=ON \
  -DGGML_NATIVE=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF
cmake --build "$work/build-hip" -j6 --target llama-cli llama-bench test-backend-ops
```

Use a fresh build directory when changing compilers. Leave `CXX` unset
or point it at the underlying host compiler, since `hipcc` invokes it for
ordinary C++ and final linking.

For a Qwen3.5 4B Q4_K smoke test set `model` to the GGUF path. The
262144-token default context requests one 8 GiB KV buffer. The tested
RX 7900 XTX RADV driver limits each buffer to 4294967292 bytes and
ggml's HIP buffer type provides no smaller maximum to its allocator.
Use the same explicit context on both paths. The model's default chat
template spends the first 32 tokens on reasoning. Add `--reasoning off`
to both CLI invocations to see a short final answer.

```sh
for layers in 0 99; do
  "$work/build-hip/bin/llama-cli" -m "$model" -ngl "$layers" -c 4096 \
    --temp 0 --seed 1 -n 32 -p "The capital of France is" --single-turn --simple-io
done
"$work/build-hip/bin/llama-bench" -m "$model" -ngl 99 -p 128 -n 32 -r 2
"$work/build-hip/bin/test-backend-ops" test -b ROCm0 -o MUL_MAT \
  -p 'type_a=q4_K,type_b=f32,.*n=(1|16|32|64|128),'
```

The HIP package names resolve under `$ROCM_PATH/lib/cmake`. The upstream
ROCm backend label identifies the selected ggml implementation. Check
`ldd -r "$work/build-hip/bin/libggml-hip.so"` for the Aurora runtime,
Aurora BLAS and Vulkan loader. This build uses ggml's defaults for
FlashAttention and `GGML_HIP_NO_VMM`, which are both on at this revision.
Pointer-array triangular solves snapshot device tables like batched GEMM
and reject active graph capture. The caller retains ownership of any
reduction scratch space supplied with `hipblasSetWorkspace`.

### Catch2

For example, run the optional Catch2 cases with a local Catch2 v3 prefix
in `$catch2` and the Aurora runtime in `build/`.

```sh
tools/hipcc --clang-spv -x hip -DUSE_CATCH2 -I"$catch2/include" \
    tests/clang_spv/clang_spv_launches.cpp -x none \
    "$catch2/lib/libCatch2Main.a" "$catch2/lib/libCatch2.a" -o build/launches
build/launches
```

For sources with kernels or launches in project headers, use the driver.
It translates those headers into a private include tree for the host pass.
Dependency generation still uses the original headers.

To inspect the generated C++ for a single file, invoke the translator
directly. It accepts the same device options and a repeatable
`--clang-arg=-flag` for additional Clang arguments. Supply matching preprocessing flags when building the host.

```sh
tools/hip_clang_spv.py examples/flash_attn2.hip build/flash.cpp
c++ -std=c++17 -O2 -Iinclude -Iexamples build/flash.cpp -Lbuild -laurora_hip -lvulkan -o build/flash
build/flash
```

Run the compiler suite on a Radeon 8060S with FP16 support using

```sh
python3 -B tests/test_clang_spv.py build "$(command -v spirv-val)"
```

The suite builds the programs in `tests/clang_spv/`, selected top-level
tests and seven examples. It checks device addresses, graph replay, HIPRTC
module metadata, flag forwarding, globals, 64-bit atomics, the descriptor
fallback and the FP16, vote and ballot launch guards.
The GGML fixture combines a quantized block array, pointer-bearing record,
device row table, signed packed dot products, half2 FMA and two explicit
32-lane reductions. It compares both rows with a CPU calculation. The
suite compiles up to three programs concurrently and runs them serially.

### Optional ROCm comparison

Set `AURORA_HIP_USE_ROCM_HEADERS=1` to opt into ROCm HIP headers and OCML
bitcode. Set `ROCM_PATH` to that installation (default `/opt/rocm`).
This mode needs `llvm-link` for OCML functions. With a native `bin/hipcc`
the suite also repeats the FP16/struct, C++17/vote, special math and
host-only cases on gfx1151. Setting `ROCM_PATH` alone never enables it.

## Earlier compatibility sweep with the descriptor backend

On 2026-12-28, `tools/hipcc --clang-spv -O3` on a Radeon 8060S with RADV
compiled all 65 top-level `tests/*.hip` programs. **64 of 65 passed** their
runtime checks, including `half.hip` and `special_math.hip`. All seven
examples passed. Every emitted shader passed validation for Vulkan 1.1
and 1.2.

`frontend_extended.hip` passed the numerical checks, then expected
`hipErrorInvalidValue` for a `size_t` value of 2³². The default backend
checks the range before narrowing to one word. Clang passes both words
of 64-bit scalars and accepts that launch. The sweep counts this as
a failed test.

On ROCm/hip-tests revision `7ec62e8`, the unmodified Catch2 sources
`catch/unit/kernel/hipAutoThreadIdx.cc` and `hipLaunchBoundsBasic.cc`
passed 32,768 and 1,024 assertions respectively. `hipPrintfKernel.cc`
was compile-tested only. Its captured-output check requires working
device printing. The compiler diagnosed the mutable symbol in
`hipTestConstant.cc`.

With `-include hip/hip_vmm_arrays.h` added to the **host** compiler
command for the upstream array declarations, `hipEmptyKernel.cc` and
`hipLaunchParmFunctor.cc` also passed. The latter checked 8,192 results
for class and struct functors. `hipDynamicShared2.cc` compiled but its
`hipFuncGetAttributes` lookup failed because the registered implementation
takes the two words of a `size_t` separately from the typed wrapper.
`math/single_precision_intrinsics.cc` still requires a host
`hip/hip_cooperative_groups.h`. The local FP32 comparisons do not establish
the upstream suite's ULP bounds.

To repeat the sweep from the repository root with libraries in `build/`,
run the following in Bash.

```sh
export AURORA_HIP_BUILD_DIR="$PWD/build"
export AURORA_HIP_SPIRV_VAL="$(command -v spirv-val)"
for input in tests/*.hip examples/{heat3d,transport,int4_search,int8_conv,babelstream,flash_attn2,flash_attn2_fp16}.hip; do
    exe="build/$(basename "$input" .hip)"
    if tools/hipcc --clang-spv -O3 "$input" -o "$exe" && "$exe"; then
        echo "PASS $input"
    else
        echo "FAIL $input"
    fi
done
```

## Translation

The installed `hip_spv_ir.py` owns LLVM bindings, type and pointer queries,
and control-flow analysis. The Clang frontend and SPIR-V emitter in
`hip_clang_spv.py` share those queries with the recursion and matrix
lowering code. Keep the helper modules beside the driver when staging a
standalone SDK. The PyTorch JIT includes their timestamps in its cache key.

The ahead-of-time GLSL generators use `tools/shader_build.py` for compilation,
validation and shared-memory reflection. Each generator still owns the
specializations and their order in the dispatch table. This helper runs
at build time and is independent of the installed HIP compiler.

Clang compiles the device side for gfx1151 with optimization and inlining.
The gfx1151 target supplies LLVM IR on both host architectures. Aurora's
device header preserves subgroup width, votes, ballots and shuffle
arguments until shader translation. Vulkan supplies the actual subgroup
width. Kernels requiring 32 lanes can pass an explicit width of 32.
LLVM scalarizes vectors and simplifies loops. The translator walks bitcode
with the LLVM C API and uses its data layout for field offsets
and pointer arithmetic. Libclang identifies kernel declarations and template
specializations. Clang's indexer also visits implicit instantiations
inside templated host functions, including Catch2 `TEMPLATE_TEST_CASE`.
Each concrete specialization forwards to a separately registered shader.
The existing Aurora host wrapper generator handles launch syntax,
registration and argument packing.

Dominators identify natural loops. Each loop becomes a structured loop with
a dedicated continue block and merge. Within a region the compiler schedules
blocks in topological order, treating nested loops as single nodes. A branch
selects the next block. LLVM switches use `OpSelectionMerge` and `OpSwitch`
with a phi for the selected successor. For 64-bit selectors the compiler
compares both words before switching on a 32-bit case index. Blocks that
some paths skip have selection guards.
Phi nodes carry live values across guards and loop backedges. This supports
nested loops, break, continue and early return. The compiler assembles and
optimizes each shader, then runs `spirv-val --target-env vulkan1.2` before
writing the host file.

## Buffer device addresses

The default Clang backend emits `OpMemoryModel PhysicalStorageBuffer64 GLSL450`
and `PhysicalStorageBufferAddresses`. Global and constant pointers travel
through arithmetic, comparisons, selects and loop phis as 64-bit byte
addresses. Null is zero. GEP sign-extends narrow indices and applies the
LLVM data layout for array strides and record offsets. At a memory access
`OpConvertUToPtr` creates a typed physical pointer. Loads and stores carry
an explicit alignment, splitting underaligned values when necessary.
Device fences, ordered global atomics and shared-memory spills select the
Vulkan memory model with queue-family scope for device synchronization.
Loads and stores that can communicate between invocations carry
`NonPrivatePointer`, including spilled shared memory. The immutable launch
packet and per-invocation frames need no such marking. Initialization of
a constant global copied into stack storage retains the marking because
the kernel can publish the copy's address.
Loading a pointer from a frame does not make its pointee private. Unknown
addresses, including mixed pointer merges, retain the conservative marking.

Kernels have no storage buffer descriptor bindings. The host packs explicit
parameters in declaration order at their device ABI alignment, preserving
record padding. Each referenced device symbol adds an aligned eight-byte
address after the explicit parameters. The block size rounds up to a
multiple of four bytes. Through 128 bytes the shader reads push constants
as a word array so it can index records dynamically. Larger blocks live
in a per-batch argument buffer. Only its 64-bit address is pushed. Graph
replay uses a fresh slot for each indirect launch.

The wrapper translates top-level pointers and pointer fields in by-value
records, including nested records and fixed arrays, with
`aurora::deviceAddress`. It passes the original pointers to the runtime for
allocation tracking. The same offsets and field patches are registered
for `hipLaunchKernel` and graph nodes. Pointers stored **in device memory**
must already be device addresses. For example, a table of `hipMalloc`
pointers can be copied with `hipMemcpy`. Copying bytes does not recursively
translate host or managed pointers or extend the lifetime of allocations
reachable only through a table.

The Clang path in `hiprtc-compile` writes `AURORA_HIP_9` bundles. After
the v8 globals list each kernel records the BDA and indirect flags, block
size, FP64 and 64-bit atomic requirements, argument specs
(`offset:size:kind`, with kind 1 for a pointer), pointer patch offsets and
hidden symbol offsets. Lists use commas and an empty list is `-`. The
legacy layout field is `-` for BDA kernels. The fast `hipvk` path keeps
its existing bundle format.

### Vulkan 1.1 fallback

Set `AURORA_HIP_DISABLE_BDA=1` when compiling and running to use logical
storage buffer descriptors. Both `hipcc` and the standalone translator accept
`--no-bda`. Recompile existing shaders when switching modes. The legacy
path validates for both Vulkan 1.1 and 1.2. It uses 32-bit byte offsets
within each descriptor, one push constant word per pointer, and a fixed
push constant budget. It cannot dereference pointers stored in records
or buffers.

## Device support

- Free functions in global or namespace scope, static kernels defined in a
  class or struct, direct and macro launches, explicit or deduced template
  specializations, `extern "C"` kernels, launch bounds, inlined helpers,
  lambdas, functors, struct methods and fixed private arrays. Parameters
  may be unnamed. A `void*` buffer can be cast to a typed device pointer.
  Device `printf` evaluates its arguments, discards output and returns zero.
  Host printing is unchanged.
- Named device, constant, external and managed globals use hidden
  arguments. Compiler-local constant tables can use initialized private
  arrays. Clang can eliminate all uses of an empty functor.
- All three axes of `threadIdx`, `blockIdx`, `blockDim` and `gridDim` use
  Vulkan invocation IDs, workgroup IDs, workgroup size and workgroup count.
- POD structs passed by value. Clang may pass a single field as a scalar.
  For an LLVM `byref` argument the shader indexes the argument block
  at the field offsets computed from the device data layout.
- `__half`, `half` and `_Float16` buffer loads, stores, arithmetic and
  conversions including `__half2float`, `__float2half` and `__float2half_rn`.
  Half arithmetic requires `Float16`, and half storage uses
  `StorageBuffer16BitAccess`. With `AURORA_HIP_DISABLE_FP16=1` the runtime rejects an
  FP16 launch with `hipErrorNotSupported`. Ordinary kernels in the same
  translation unit remain usable.
- `__hip_bfloat16` buffers use the same 16-bit storage and launch guard as
  half buffers. FP32 narrowing rounds to nearest even and preserves NaNs.
  Widening places the BF16 bits in the high half of an FP32 word.
- Global byte and halfword accesses use native 8- and 16-bit storage.
  Narrow atomic updates retry a compare-and-swap on the aligned containing
  word to preserve adjacent lanes. Shared subword stores use the same
  read-modify-write strategy.
- Static shared memory and aliased `extern __shared__` arrays. Specialization
  IDs 0–2 set the block dimensions. ID 3 sets the dynamic size in words.
  Each kernel has its own specialization. Supply a positive multiple of
  four bytes at launch for a dynamic kernel.
- `__syncthreads()` uses a workgroup control barrier with acquire-release
  semantics for shared and storage-buffer memory. All threads in a workgroup
  must reach each barrier. Block count, AND and OR reductions reuse one
  shared scratch word.
- `__any` and `__all` use subgroup vote. `__ballot` and `__activemask` use
  subgroup ballot, returning the low two mask words for up to 64 lanes.
  `AURORA_HIP_DISABLE_VOTE=1` and `AURORA_HIP_DISABLE_BALLOT=1` independently
  reject launches requiring the disabled feature with `hipErrorNotSupported`.
- `__shfl`, `__shfl_xor`, `__shfl_up` and `__shfl_down` handle 32-bit values
  and native or constant power-of-two widths. Half, half2 and 64-bit
  values use one or two 32-bit shuffles. `warpSize` comes from Vulkan.
  The runtime checks subgroup features and the minimum explicit width.
- Relaxed global and shared 32-bit integer add, subtract, min, max, bitwise
  operations, exchange, CAS and wrapping increment/decrement. FP32 exchange
  preserves bits. FP32 add retries integer CAS, including for NaN inputs.
  Atomic suffixes `_block` and `_system` use the same Vulkan scopes as
  the ordinary calls. Shared memory uses workgroup scope and global
  memory uses device scope. Concurrent host atomics are unsupported.
- FP32 arithmetic, FMA, rounding, min/max, absolute value, sign copy,
  classification, positive difference and nextafter. Exponentials and
  logarithms include bases 2 and 10, `expm1f` and `log1pf`. Also supported
  are power, square and cube roots and their reciprocals, hypot and its
  reciprocal, trigonometric and hyperbolic functions and their inverses,
  `sincosf`, `sinpif`, `cospif`, `erff`, `erfcf`, `fmodf`, `remainderf`,
  `ldexpf`, `scalbnf`, `frexpf`, `modff`, `ilogbf` and `logbf`. HIP fast
  math, saturation and round-to-nearest FP32 intrinsics use shader FP32
  operations. The device shim uses short series near zero for `expm1f`
  and `log1pf` and a polynomial approximation for the error functions.
  Accuracy depends on the Vulkan implementation. The special math fixture
  checks 63 outputs per input against a host reference plus infinity and
  NaN classification. It uses exact checks for the selected decomposition,
  remainder and classification inputs.
- Integer operations include leading-zero count, population count, bit
  reversal and packed dot products.
- Paired 32-bit words implement 64-bit integer loads, stores, add, subtract,
  multiply, shifts, comparisons, bitwise operations and signed and unsigned
  division and remainder. Division uses a 64-step restoring loop. These
  integer operations coexist with native 64-bit address arithmetic.
- FP64 and 64-bit atomics require the corresponding device features.

## Portable math precision

Global C functions and the corresponding C++ `std::` overloads use
LLVM intrinsics, GLSL.std.450 instructions and inline arithmetic.
Double arithmetic, FMA, square root, rounding, min/max, sign and exponent
operations use FP64. GLSL transcendental functions use FP32. The default
double overloads for trigonometric, hyperbolic, exponential, logarithmic,
power, cube root, hypot, error and gamma functions narrow to float and
widen the result. Expect FP32 range and precision, including overflow,
underflow and loss of accuracy near poles and on large arguments.
Half and BF16 math generally evaluates in float and rounds on conversion.

The portable library-math fixture checks positive and negative samples
from 0.125 through 7.25 in magnitude, plus 256 single-precision samples
and 32 half pairs. For approximate functions it accepts absolute error
up to `3e-5 * max(1, abs(reference))` or the original ULP tolerance.
The exact remainder and nextafter checks remain. The optional OCML run
retains the extreme FP64 inputs through 1.7e308 and the original ULP
limits. These are fixture tolerances, not general accuracy guarantees.
The Bessel J and Y series use FP64 accumulators, and forward recurrence
can lose accuracy near zero. Device clocks are logical invocation
counters. Device assertions and printing produce no host diagnostics.

## Limits

Host and device record layouts must agree. Unions with pointer fields
have no reliable active-member information and are rejected. Device
symbol initializers cannot relocate pointers to other symbols. Irreducible
control flow, non-inlined device calls and some vector operations remain
unsupported. The host code must parse in Clang HIP mode and compile as
ordinary C++ with Aurora headers. Unsupported LLVM instructions produce a translation
diagnostic.
