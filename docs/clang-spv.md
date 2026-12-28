# Clang HIP to Vulkan

`tools/hipcc --clang-spv` compiles HIP device code with Clang and embeds
Vulkan compute shaders in a C++17 host program. The default backend is
`hipvk`. Set `AURORA_HIP_CLANG_SPV=1` to select Clang for all HIP inputs in
a build. CUDA inputs and `--genco` continue to use the default backend.

Use matching LLVM 23 tools (`clang++`, `opt`,
`libLLVM.so`, Python `clang.cindex` and libclang), ROCm headers under
`/opt/rocm` and SPIRV-Tools. Build the host with the Aurora headers and
runtime. From the repository root, run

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

To inspect the generated C++, invoke the translator directly. It accepts
the same device options and a repeatable `--clang-arg=-flag` for additional
Clang arguments. Supply matching preprocessing flags when building the host.

```sh
tools/hip_clang_spv.py examples/flash_attn2.hip build/flash.cpp
c++ -std=c++17 -O2 -Iinclude -Iexamples build/flash.cpp -Lbuild -laurora_hip -lvulkan -o build/flash
build/flash
```

Run the compiler suite on a Radeon 8060S with FP16 support using

```sh
python3 -B tests/test_clang_spv.py build "$(command -v spirv-val)"
```

The suite builds the five programs in `tests/clang_spv/`, the vote,
block vote, BF16 and packed-half tests, and seven examples. It also checks
flag forwarding, unsupported atomics and the FP16, vote and ballot launch
guards. When `/opt/rocm/bin/hipcc` is present, the FP16/struct and C++17/vote
fixtures run again under native ROCm for gfx1151. The suite compiles up
to three programs concurrently and runs them serially.

## Compatibility sweep

On 2026-12-28, on a Radeon 8060S with RADV, `tools/hipcc --clang-spv -O3`
compiled 63 of the 65 top-level `tests/*.hip` programs. **62 of 65 passed**
their runtime checks. All four additional examples passed, for **66 of 69**
overall. Each generated shader was validated for Vulkan 1.1 and 1.2.
The examples checked 7,315 cells over 24 heat diffusion steps, 73 transport
graph updates, 56,705 exact INT4 scores and 37,145 exact INT8 outputs.
The separate `clang_spv` CTest passed in 19.83 seconds, including both
native comparisons. The C++17 fixture exercises all four integer division
and remainder operations, all shift counts from 0 through 63, and masks
on a 32-thread workgroup.

### Remaining gaps

- `half.hip` failed during ROCm header type checking of the host code.
  It uses Aurora's `hasHalf` field, comparisons between half and integer
  values and a conversion from volatile half.
- `special_math.hip` stopped at `__ocml_expm1_f32`. The kernel also needs
  `log1pf` and `copysignf` lowering.
- `frontend_extended.hip` compiled and passed its numerical checks. It
  expects the default backend's rejection of an out-of-32-bit-range
  scalar. The Clang wrapper passes both words of the 64-bit argument.

To repeat the sweep from the repository root with libraries in `build/`,
run the following in Bash.

```sh
export AURORA_HIP_BUILD_DIR="$PWD/build"
export AURORA_HIP_SPIRV_VAL="$(command -v spirv-val)"
for input in tests/*.hip examples/{heat3d,transport,int4_search,int8_conv}.hip; do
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
specializations. The existing Aurora host wrapper generator handles launch
syntax, registration and buffer subviews.

Dominators identify natural loops. Each loop becomes a structured loop with
a dedicated continue block and merge. Within a region the compiler schedules
blocks in topological order, treating nested loops as single nodes. A branch
selects the next block. LLVM switches use `OpSelectionMerge` and `OpSwitch`
with a phi for the selected successor. For 64-bit selectors the compiler
compares both words before switching on a 32-bit case index. Blocks that
some paths skip have selection guards.
Phi nodes carry live values across guards and loop backedges. This supports
nested loops, break, continue and early return. The compiler assembles and
optimizes every shader, then runs `spirv-val` for both Vulkan 1.1 and 1.2
before writing the host file.

## Device support

- Top-level kernels, direct and macro launches, explicit or deduced template
  specializations, `extern "C"` kernels, launch bounds, inlined helpers,
  lambdas, functors, struct methods and fixed private arrays. Read-only
  globals with constant initializers in LLVM address spaces 1 and 4,
  including `constexpr` lookup tables, become initialized private arrays.
- All three axes of `threadIdx`, `blockIdx`, `blockDim` and `gridDim` use
  Vulkan invocation IDs, workgroup IDs, workgroup size and workgroup count.
- Small POD structs passed by value. The host copies the object representation
  into consecutive 32-bit push constants, preserving padding. Clang may pass
  a single field as a scalar. For an LLVM `byref` argument the shader indexes
  those words at the byte offsets computed from the device data layout.
- `__half`, `half` and `_Float16` buffer loads, stores, arithmetic and
  conversions including `__half2float`, `__float2half` and `__float2half_rn`.
  The shader declares `SPV_KHR_16bit_storage`, `StorageBuffer16BitAccess`
  and `Float16`. With `AURORA_HIP_DISABLE_FP16=1` the runtime rejects an
  FP16 launch with `hipErrorNotSupported`. Ordinary kernels in the same
  translation unit remain usable.
- `__hip_bfloat16` buffers use the same 16-bit storage and launch guard as
  half buffers. FP32 narrowing rounds to nearest even and preserves NaNs.
  Widening places the BF16 bits in the high half of an FP32 word.
- Signed and unsigned 8- and 16-bit integers use bit fields in 32-bit words.
  Shared and storage-buffer subword stores retry a compare-and-swap so
  adjacent lanes can update different parts of the same word.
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
- FP32 FMA, exp, log, square root, inverse square root, sine, cosine, min,
  max, absolute value and rounding. Transcendental accuracy depends on the
  Vulkan implementation. Integer operations include leading-zero count,
  population count, bit reversal and packed dot products.
- Paired 32-bit words implement 64-bit integer loads, stores, add, subtract,
  multiply, shifts, comparisons, bitwise operations and signed and unsigned
  division and remainder. Division uses a 64-step restoring loop. These
  instructions require no Vulkan `Int64` capability.

## Limits

Name all parameters. Pointers, integer scalars through 64 bits, FP32,
half values and POD structs must fit the device's push constant budget,
counting one subview word per pointer. 64-bit integers take two words.
Structs require matching host and device layouts and cannot contain
device pointers. Use direct launches or `hipLaunchKernelGGL` for packed
parameters. The address-based launch ABI cannot describe their layout.
Buffer offsets are 32-bit byte offsets. Half and BF16 buffers accept
two-byte-aligned subviews. Other subviews need word alignment and a full
word for byte and halfword loads and stores. Pointer merges must stay within
one allocation. Unsupported cases include irreducible control flow,
non-inlined device functions, arbitrary vector operations, volatile memory,
mutable device globals and FP64. The runtime does not enable Vulkan 64-bit
atomics, so the compiler diagnoses 64-bit `atomicAdd` and `atomicCAS` at
translation time. Host code must parse with ROCm headers and compile with
Aurora headers. Unsupported LLVM instructions produce a translation diagnostic.
