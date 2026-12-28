# Triton kernels on Aurora HIP

The experimental adapter accepts a Triton JIT function and an explicit
signature. It asks Triton for its typed intermediate representation,
lowers supported instructions to portable HIP or cooperative-matrix GLSL
and compiles the result to SPIR-V. Each program maps to one Vulkan workgroup. Vector
kernels use one invocation per element. Matrix kernels distribute a tile
across up to 256 invocations. The compiler works offline and execution
uses the Vulkan driver.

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

## Row reductions and softmax

The adapter inlines JIT helper functions using Triton's compiler pass and
checks the operations and data flow in each reduction body. For a
power-of-two block, it lowers a one-dimensional `tl.sum` of FP32 or
32-bit integers, and `tl.min` or `tl.max` of finite FP32 values, to a
shared array and a synchronized binary tree. Each reduction consumes
four bytes of workgroup memory per lane. The result is available to every
lane. Only lane zero writes a scalar output. If the final block is short,
supply an appropriate identity in masked loads, such as zero for a sum.

[Row softmax](../examples/triton_softmax.py) subtracts the maximum, computes
FP32 exponentials and divides by the sum. Each row has exactly 128 columns.
The [portable client](../examples/triton_softmax.cpp) uses a packed HIP
argument buffer to run the compiled module. It checks every probability,
each row sum and a guard after the last row.

```sh
python3 examples/triton_softmax.py --export build-shared/softmax.bundle
build-shared/triton_softmax build-shared/softmax.bundle
```

## Masked RMS normalization

[The RMSNorm and ReLU kernel](../examples/triton_rmsnorm.py) loads up to
128 half values per row. Masked lanes contribute zero to the squared sum.
The kernel divides by the actual column count, computes a reciprocal
square root in FP32 and uses `tl.where` to clamp negative values to zero.
The [native client](../examples/triton_rmsnorm.cpp) checks four row widths,
including an odd FP16 allocation offset, zero rows and small values.

```sh
python3 examples/triton_rmsnorm.py --export build-shared/rms.bundle
build-shared/triton_rmsnorm build-shared/rms.bundle
```

FP32 math lowering covers exponential and logarithm in natural and
base-two forms, square root and reciprocal square root. The adapter also
accepts integer-to-FP32 conversions and numeric selection with supported
comparisons.

## Tiled matrix multiplication

[The matmul example](../examples/triton_matmul.py) takes row-major
`A[M,K]` and `B[K,N]` of the same type and writes `C[M,N]` in FP32. The
default run checks both FP32 and FP16 inputs against NumPy with FP64
accumulation. It uses M×N×K sizes 256×256×256, 137×193×95 and 512×512×512.
Select a fused activation to apply it in FP32 after the K loop.

```sh
python3 examples/triton_matmul.py --benchmark
python3 examples/triton_matmul.py --activation relu
python3 examples/triton_matmul.py --activation silu --dtype fp16
python3 examples/triton_matmul.py --export build-shared/mm.bundle
python3 examples/triton_matmul.py --dtype fp16 --export build-shared/mm16.bundle
python3 tests/test_spirv.py spirv-val build-shared/mm.bundle build-shared/mm16.bundle
```

Export needs no device. The default bundle uses FP32 inputs and no activation.
Portable bundles take three pointers followed by signed 32-bit M, N and K.
Launch 256 threads along x with grid
`(triton.cdiv(M, 32), triton.cdiv(N, 32))`. Each lane owns the row-major
positions `t + p * block`. Masks zero-fill partial input tiles and guard
the final store. The output accumulator stays FP32 across the K loop.

### Selecting the dot implementation

`Kernel` queries the selected device through `aurora::coopMatrixCaps()`.
On devices with 32- or 64-lane subgroups and the FP16×FP16→FP32 subgroup
shape, the compiler lowers eligible `tt.dot` operations to 16×16×16
cooperative fragments. M, N and K **tile dimensions** must all be
multiples of 16. The runtime matrix dimensions may be odd. The generated
GLSL uses `GL_KHR_cooperative_matrix` and the Vulkan memory model.
`glslc` targets Vulkan 1.2 with SPIR-V 1.3 and the KHR extensions.

For a general cooperative dot, lanes stage both inputs in shared FP16
arrays. A shared FP32 tile connects the subgroup accumulator to scalar
Triton operations. This costs `2*K*(M+N) + 4*M*N` bytes per dot for
tile sizes M, N, K. The compiler also recognizes the masked row-major
matrix product with a zero-initialized `tl.dot(a, b, acc)` loop and a
direct output store. When the whole grid covers complete tiles and
buffer offsets and row strides are 16-byte aligned, subgroups load and
store fragments directly and keep accumulators in registers. Otherwise
the shader uses the masked shared path. The local FP16 example uses
32×64×16 tiles for this product. Fused activations use 32×32×16.

FP32, unsupported devices and unsupported shapes use the portable
implementation. It stages both inputs in FP32 and uses scalar FP32
fused multiply-adds. It needs `4*K*(M+N)` bytes per dot. Set
`AURORA_HIP_DISABLE_COOPMAT=1` before launching Python to force this path.

### FlashAttention-2 forward

[The Triton kernel](../examples/triton_flash_attn.py) computes one
self-attention head with Q, K and V of shape `[S, 64]`. A program loads
16 queries once and streams 32 keys and values per iteration. It uses
`tl.dot(q, tl.trans(k))`, masks invalid and optional future positions,
and updates the maximum and denominator for each row. The previous output
accumulator is rescaled before `tl.dot(p.to(v.dtype), v, acc)`. The
final division writes FP32 output. The kernel never stores an S×S
matrix in device memory. Both mask modes visit every key block.

The compiler folds a transpose used only as a dot's right operand into
the shared load layout. Other 2D transposes exchange elements through
shared memory. Axis-1 reductions stage columns together and fold each row
in FP32 for the attention maximum and sum. Total static shared storage is
21,696 bytes for the cooperative kernel and 26,816 bytes for the portable
one. FP16 rounds probabilities before the second dot. The example checks
both masks and both input types at S=137, 512 and 1024 against FP64 NumPy.

```sh
python3 examples/triton_flash_attn.py --benchmark
AURORA_HIP_DISABLE_COOPMAT=1 python3 examples/triton_flash_attn.py --benchmark --dtype fp16
python3 examples/triton_flash_attn.py --export build-shared/attention.bundle
python3 examples/triton_flash_attn.py --causal --dtype fp16 --subgroup 64 --export build-shared/causal64.bundle
python3 tests/test_spirv.py spirv-val build-shared/attention.bundle build-shared/causal64.bundle
```

The launch arguments are Q, K, V, Out, signed 32-bit S and FP32 scale
(normally 0.125). Use `triton.cdiv(S, 16)` groups along x. Pass
`--causal` or `--no-causal` to select one mask. Export defaults to
non-causal FP32 with 256 threads per workgroup.

### Device-specific exports

Both examples export portable bundles by default. Add `--dtype fp16`
and `--subgroup 32` or `--subgroup 64` to target a known cooperative
device offline. Use the exact workgroup size printed by the exporter.
Matmul exports keep the 32×32 grid tile for both paths. The bundle
metadata records half support and a minimum subgroup size. It cannot
enforce the exact subgroup width or matrix shape, so only launch a
specialized bundle on a matching device. The integration tests also
validate the cooperative binaries for Vulkan 1.2 and check the
disassembly for `OpCooperativeMatrixMulAddKHR`.

## Radeon 8060S measurements

On 2026-12-28, Framework ran RADV Mesa 26.3.2, Triton 3.8.0 and NumPy
2.3.5 with 64-lane subgroups. Each FP16 cell is the median of three
runs in the order enabled, disabled, disabled, enabled, enabled,
disabled. Each FP32 cell comes from one run. Each run reports the
median of seven batch means. Wall time includes Python submission and
one synchronization per batch. Compilation, allocation and NumPy
checks are outside the timer.

Matmul used no activation, FP32 output and one full warmup batch before
timing 100 mapped launches per batch. Rates count `2*M*N*K` operations.

| Matmul | FP16 cooperative | FP16 portable | FP32 portable |
| --- | ---: | ---: | ---: |
| 512³ | 22.8 µs / 11.76 TFLOP/s | 70.7 µs / 3.80 TFLOP/s | 70.2 µs / 3.82 TFLOP/s |
| 1024³ | 105.5 µs / 20.36 TFLOP/s | 537.5 µs / 4.00 TFLOP/s | 542.2 µs / 3.96 TFLOP/s |

Batch length matters, especially at 512³. With the previous one-launch
warmup and 20 launches per batch, the same FP16 cooperative shader
measured 30.4 µs (8.82 TFLOP/s) at 512³ and 112.6 µs (19.06 TFLOP/s)
at 1024³. The corresponding portable medians were 73.8 and 550.7 µs.

Attention used one correctness warmup and 20 launches per batch.
Reported rates in the example count both full dot products
(`4*S*S*D` operations), including masked positions.

| Attention, D=64 | FP16 cooperative | FP16 portable | FP32 portable |
| --- | ---: | ---: | ---: |
| S=512 | 69.1 µs | 92.1 µs | 96.6 µs |
| S=512 causal | 74.8 µs | 96.5 µs | 96.6 µs |
| S=1024 | 189.4 µs | 304.5 µs | 305.4 µs |
| S=1024 causal | 189.8 µs | 307.8 µs | 301.9 µs |

These measurements cover one shared host. The 32-lane variants were
compiled and validated offline. Apple Silicon performance is unmeasured.

## Limits

Use `aurora_triton.Kernel` explicitly. The adapter does not install a
Triton driver or replace the default `kernel[grid]` launcher. The adapter
supports masked FP16 and FP32 arithmetic, a subset of 32-bit integer
operations, vector and row reductions and 2D tiles with power-of-two
dimensions. A matrix kernel can hold up to 64 elements per lane per
tensor. The compiler rejects kernels exceeding 32 KiB of total static
shared memory, including reductions and broadcasts of loaded vectors.
Floating sums can differ in their last bits due to evaluation order.

Use positive-step `range` loops with uniform signed 32-bit bounds. Loop
state can include scalars, tensors and offsets into a fixed pointer base.
All values yielded at the end of an iteration update simultaneously.
General branching, custom reduction bodies, cross-workgroup reductions
and batched rank-three dot operands are unsupported.

Both `run` and `enqueue` accept a positive integer grid or a tuple of
one to three positive integers. Omitted dimensions default to one.
`tl.program_id(axis)` and `tl.num_programs(axis)` map axes 0, 1 and 2
to Vulkan's x, y and z workgroup IDs and counts.

Use one writable, contiguous NumPy array per pointer with `run`. The
caller is responsible for indexing and mask bounds. This launcher
copies all arrays in and out for each call, shares identical
array views, and rejects partial overlaps. Use the kernel as a context
manager to release its module. Do not pass untrusted code or images.

## Verifying portable images

Configure the shared build with `AURORA_TRITON_PYTHON` and run
`ctest --test-dir build-shared -R '_load$' --output-on-failure`. Each
client triggers its own export fixture. If `spirv-val` is available, a
second fixture validates the exact exported words for Vulkan 1.1 and
checks FP16 and subgroup capabilities against the module metadata
before the native client loads the file. The RMSNorm client skips
execution on devices without FP16.

## Reusing mapped buffers

Use `kernel.enqueue(grid, *args)` with [mapped arrays](array.md) for every
pointer argument. This submits asynchronously without the per-call copies
of the NumPy launcher. Call `ar.synchronize()` before CPU access.
The same operations can be captured together with hipBLAS calls.

```python
with ar.capture() as graph:
    ar.gemm(a, b, scores)
    kernel.enqueue(11, scores, out)
graph.replay()
ar.synchronize()
graph.close()
```

The [integration test](../tests/test_triton.py) changes the inputs between
three replays and checks results after closing the module and intermediate
array. As with the copying launcher, provide valid bounds for every access.

The mapped attention test captures two batched matrix products around
an in-place Triton softmax. It checks six independent heads with 17
queries, 128 keys and 23 output channels against double-precision NumPy.
Each replay uses new queries, keys and values. Exporting the result
through CPU DLPack waits for the queued operations.
