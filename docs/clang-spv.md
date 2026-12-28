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
python3 tools/hip_clang_spv.py examples/flash_attn2.hip build/flash.cpp
c++ -std=c++17 -O2 -Iinclude -Iexamples build/flash.cpp -Lbuild -laurora_hip -lvulkan -o build/flash
build/flash
```

Run the compiler suite on a Radeon 8060S with FP16 support using

```sh
python3 -B tests/test_clang_spv.py build "$(command -v spirv-val)"
```

This runs all four programs in `tests/clang_spv/`, BabelStream and both
FlashAttention-2 examples. It also checks flag forwarding, unsupported
atomics and the FP16 launch guard. When `/opt/rocm/bin/hipcc` is present,
the FP16 and struct test runs again under native ROCm for gfx1151.

## Translation

Clang compiles the device side for gfx1151 with optimization and inlining.
A temporary device header preserves native subgroup width and shuffle
arguments before ROCm can fold them into AMD-specific operations. LLVM
scalarizes vectors, lowers switches and simplifies loops. The translator
walks bitcode with the LLVM C API and uses its data layout for field offsets
and pointer arithmetic. Libclang identifies kernel declarations and template
specializations. The existing Aurora host wrapper generator handles launch
syntax, registration and buffer subviews.

Dominators identify natural loops. Each loop becomes a structured loop with
a dedicated continue block and merge. Within a region the compiler schedules
blocks in topological order, treating nested loops as single nodes. A branch
selects the next block. Blocks that some paths skip have selection guards.
Phi nodes carry live values across guards and loop backedges. This supports
nested loops, break, continue and early return. The compiler assembles and
optimizes every shader, then runs `spirv-val` for both Vulkan 1.1 and 1.2
before writing the host file.

## Device support

- Top-level kernels, direct and macro launches, explicit or deduced template
  specializations, inlined helpers, struct methods and fixed private arrays.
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
- Static shared memory and aliased `extern __shared__` arrays. Specialization
  IDs 0–2 set the block dimensions. ID 3 sets the dynamic size in words.
  Each kernel has its own specialization. Supply a positive multiple of
  four bytes at launch for a dynamic kernel.
- `__syncthreads()` uses a workgroup control barrier with acquire-release
  semantics for shared and storage-buffer memory. All threads in a workgroup
  must reach each barrier.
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
  multiply, shifts, comparisons and bitwise operations.

## Limits

Name all parameters. Pointers, 32-bit scalars, half values and POD structs
must fit the device's push constant budget, counting one subview word per
pointer. Structs require matching host and device layouts and cannot contain
device pointers. Use direct launches or `hipLaunchKernelGGL` for packed
parameters. The address-based launch ABI cannot describe their layout.
Buffer offsets are 32-bit byte offsets. Half buffers accept two-byte-aligned
subviews. Other subviews must be word aligned, with an accessible enclosing
word for byte and halfword loads. Pointer merges must stay within
one allocation. Unsupported cases include irreducible control flow,
non-inlined device functions, arbitrary vector operations, volatile memory,
subword stores outside half buffers, FP64 and 64-bit division. The runtime
does not enable Vulkan 64-bit atomics, so the compiler diagnoses 64-bit
`atomicAdd` and `atomicCAS` at translation time. Host code
must parse with ROCm headers and compile with Aurora headers. Unsupported
LLVM instructions produce a translation diagnostic.
