# Clang HIP to Vulkan

`tools/hipcc --clang-spv` compiles HIP device code with Clang and embeds
Vulkan compute shaders in a C++17 host program. The default backend is
`hipvk`. Set `AURORA_HIP_CLANG_SPV=1` to select Clang for all HIP inputs in
a build. CUDA inputs and `--genco` continue to use the default backend.

Use matching LLVM 23 tools (`clang++`, `opt`,
`libLLVM.so`, Python `clang.cindex` and libclang), ROCm headers under
`/opt/rocm` and SPIRV-Tools. Build the host with the Aurora headers and
runtime. Clang targets Vulkan 1.2 and SPIR-V 1.5 by default. The adapter
must support buffer device addresses and shader Int64, plus the scalar
and subgroup features used by the kernel. Set `ROCM_PATH` to use another
ROCm installation. From the repository root, run

```sh
cmake -S . -B build
cmake --build build --target aurora_hip aurora_hipblas
tools/hipcc --clang-spv -O3 -Iexamples -DNDEBUG examples/flash_attn2_fp16.hip -lhipblas -o build/flash16
build/flash16
AURORA_HIP_CLANG_SPV=1 tools/hipcc examples/babelstream.hip -o build/stream
build/stream
```

Set `AURORA_HIP_BUILD_DIR` if the libraries are outside `build/`. The driver
needs `hip_clang_spv.py` alongside `hipcc`. It forwards `-I`, `-D`, `-U`,
`-isystem`, `-include` and `-O` options to the device and host compilers.
The device pass uses ROCm's HIP headers and defaults to `-O2`. At `-O0`
LLVM still inlines helpers and promotes stack variables before translation.

For CMake projects compiling HIP as C++, use `-x hip` before `.cc` or
`.cpp` inputs. Reset the language with `-x none` before passing objects
or archives. Translation units without kernels still compile and link.
In Clang mode the driver accepts and discards `--offload-arch=...`,
`--amdgpu-target=...`, `-fgpu-rdc`, `-fno-gpu-rdc` and `-mprintf-kind=...`.
These options do not enable relocatable device code, select a Vulkan
adapter or change device printing.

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
When `/opt/rocm/bin/hipcc` is present, it repeats the FP16/struct,
C++17/vote, special math and host-only cases on native ROCm for gfx1151.
It compiles up to three programs concurrently and runs them serially.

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

Clang compiles the device side for gfx1151 with optimization and inlining.
A temporary device header preserves native subgroup width, votes, ballots
and shuffle arguments before ROCm can fold them into AMD-specific operations.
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
Workgroup and private memory keep their logical storage classes. A choice
between these classes still needs a branch at the access.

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
storage buffer descriptors. The standalone translator also accepts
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
  and native or constant power-of-two widths. `warpSize` comes from Vulkan.
  The runtime checks subgroup features and the minimum explicit width.
- Relaxed global and shared 32-bit integer add, subtract, min, max, bitwise
  operations, exchange, CAS and wrapping increment/decrement. FP32 exchange
  preserves bits. FP32 add retries integer CAS, including for NaN inputs.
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

## Limits

Host and device record layouts must agree. Unions with pointer fields
have no reliable active-member information and are rejected. Device
symbol initializers cannot relocate pointers to other symbols. Irreducible
control flow, non-inlined device calls and some vector operations remain
unsupported. Host code must parse with ROCm headers and compile with
Aurora headers. Unsupported LLVM instructions produce a translation
diagnostic.
