# Triton kernels on Aurora HIP

The experimental adapter accepts a Triton JIT function and an explicit
signature. It asks Triton for its typed intermediate representation,
translates supported instructions into an Aurora HIP kernel and compiles
the result to SPIR-V. Each program maps to one Vulkan workgroup. Vector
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
Both modules take three pointers followed by signed 32-bit M, N and K.
Launch 256 threads along x per workgroup with grid
`(triton.cdiv(M, 32), triton.cdiv(N, 32))`. The vector-add native loader
has a different argument layout.

Each workgroup computes a 32×32 output tile. The K loop advances by 16
and carries the accumulator in registers. The compiler flattens each
tile in row-major order. Lane `t` owns positions `t + p * block`, so a lane
in this example computes four output elements. Row and column offsets
broadcast into independent 2D addresses and masks. Loads substitute zero
outside A and B, and the final store masks both output dimensions.

For each `tl.dot`, lanes stage A and B in shared FP32 arrays, widening
FP16 inputs first. A barrier makes both tiles visible, then each lane
uses FP32 fused multiply-adds for its output elements. A second barrier
protects readers before the next iteration overwrites the tiles.
The dot uses `4 * BLOCK_K * (BLOCK_M + BLOCK_N)` bytes of shared memory,
4 KiB here. This path uses scalar arithmetic and IEEE input precision.
It does not require matrix instructions or call a BLAS library.

### Radeon 8060S measurement

On 2026-12-28, Framework with RADV Mesa 26.3.2 and Triton 3.8.0 ran the
512×512×512 case with no activation and FP32 output. Each row summarizes
seven batches of 20 mapped launches after a correctness warmup.

| Input | Median per launch | Range of batch means | TFLOP/s |
| --- | ---: | ---: | ---: |
| FP32 | 72.8 µs | 71.6–127.6 µs | 3.687 |
| FP16 | 79.5 µs | 78.3–134.3 µs | 3.378 |

The example divides `2 * M * N * K` by the median seconds per launch and
10¹². Wall time includes Python submission and one synchronization per
batch. Compilation, allocation and NumPy checks are outside the timer.
These are observations from one run on a shared host. FP16 changes input
storage while the arithmetic and shared tiles stay FP32.

## Limits

Use `aurora_triton.Kernel` explicitly. The adapter does not install a
Triton driver or replace the default `kernel[grid]` launcher. The adapter
supports masked FP16 and FP32 arithmetic, a subset of 32-bit integer
operations, the vector reductions above and 2D tiles with power-of-two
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
