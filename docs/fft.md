# Complex FFTs

Include `<hipfft/hipfft.h>` and link `aurora_hipfft`. With the Aurora `hipcc`
driver, use `-lhipfft` for HIP or `<cufft.h>` and `-lcufft` for CUDA source
aliases. Plans support single-precision complex transforms with positive
power-of-two dimensions. One-dimensional plans take a positive batch count.
Each batch follows the previous one immediately. Each
`hipfftComplex` stores the real component in `x` and the imaginary component in
`y`. Both arrays must reside in Aurora HIP allocations.

```cpp
hipfftHandle plan{};
hipfftPlan1d(&plan, 1024, HIPFFT_C2C, 4);
hipfftSetStream(plan, stream);
hipfftExecC2C(plan, input, output, HIPFFT_FORWARD);
hipfftExecC2C(plan, output, output, HIPFFT_BACKWARD);
hipStreamSynchronize(stream);
hipfftDestroy(plan);
```

This example assumes two buffers of 4096 complex values each. Check every
return code in production. The forward transform uses a negative exponent.
Neither direction normalizes the output, so the example produces 1024 times
the input. `HIPFFT_INVERSE` is an alias for `HIPFFT_BACKWARD`.

For a row-major matrix, use `hipfftPlan2d(&plan, rows, cols, HIPFFT_C2C)`.
The last dimension is contiguous. Execution first transforms each row, then
transforms the columns in place using a stride of `cols`. The result retains
the original matrix layout. A forward and backward pair scales the input by
`rows * cols`.

Each axis enqueues a bit-reversal permutation and one radix-2 butterfly kernel
per stage. The output array supplies all working storage. Identical input
and output pointers select in-place swaps. Disjoint subviews of a single
allocation are valid, but partially overlapping arrays are rejected. The
plan holds only host metadata and defaults to the null stream. Keep the
buffers alive until the stream finishes.

The shader indexes interleaved floats with 32-bit offsets. The plan rejects
more than 2,147,483,647 complex values across all batches. Device storage
buffer limits may be lower. Real transforms, other precisions, arbitrary
user-specified strides and transforms of rank three or higher are outside
this subset.

The `fft` test checks both directions against an independent double-precision
CPU DFT at lengths 1, 2, 8, 64 and 512 and on non-square matrices up to
32 by 16. It also checks buffer boundaries,
preservation of out-of-place input, invalid sizes and a 1024-point round trip
using two allocations.
