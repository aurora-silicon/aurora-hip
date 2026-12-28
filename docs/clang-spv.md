# Clang HIP to Vulkan

`tools/hip_clang_spv.py` translates a HIP translation unit into C++17 with
embedded compute shaders. Use matching LLVM 23 tools (`clang++`, `opt`,
`libLLVM.so`, Python `clang.cindex` and libclang), ROCm headers under
`/opt/rocm` and SPIRV-Tools. Build the host with the Aurora headers and
runtime. From the repository root, run

```sh
cmake -S . -B build
cmake --build build --target aurora_hip
python3 tools/hip_clang_spv.py examples/flash_attn2.hip build/flash.cpp
c++ -std=c++17 -O2 -Iinclude -Iexamples build/flash.cpp -Lbuild -laurora_hip -lvulkan -o build/flash
build/flash
```

The same commands work with `examples/babelstream.hip` and the programs in
`tests/clang_spv/`. For a native comparison on the Radeon 8060S, run

```sh
/opt/rocm/bin/hipcc -std=c++17 -O2 --offload-arch=gfx1151 \
    tests/clang_spv/clang_spv_loops_atomics.hip -o build/native
build/native
```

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
- Static shared memory and aliased `extern __shared__` arrays. Specialization
  IDs 0–2 set the block dimensions. ID 3 sets the dynamic size in words.
  Supply a positive multiple of four bytes at launch for a dynamic kernel.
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

Kernel arguments must be named pointers or 32-bit scalars. Buffer offsets
are 32-bit byte offsets. Subviews must be word aligned. Byte and halfword
loads require an accessible enclosing word. Pointer merges must stay within
one allocation. Unsupported cases include irreducible control flow,
non-inlined device functions, arbitrary vector operations, volatile memory,
subword stores, FP16, FP64, 64-bit division and 64-bit atomics. Host code
must parse with ROCm headers and compile with Aurora headers. Unsupported
LLVM instructions produce a translation diagnostic.
