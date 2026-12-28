# Complex and real FFTs

Include `<hipfft/hipfft.h>` and link `aurora_hipfft`. With the Aurora `hipcc`
driver, use `-lhipfft` for HIP or `<cufft.h>` and `-lcufft` for CUDA source
aliases. Plans support single-precision 1D real and complex transforms
and 2D complex transforms with positive power-of-two dimensions. One-dimensional plans take a positive batch count.
Each batch follows the previous one immediately. Each
`hipfftComplex` stores the real component in `x` and the imaginary component in
`y`. Both arrays must reside in Aurora HIP allocations.

## Complex transforms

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

## Real transforms

For a length `N` real signal, create an `HIPFFT_R2C` plan for the forward
transform and an `HIPFFT_C2R` plan for the inverse. The forward transform
returns the first `N / 2 + 1` complex bins, including DC and, for even
lengths, Nyquist. The omitted negative frequencies are the conjugates of
the corresponding positive frequencies. Supply real-valued DC and Nyquist
bins for the inverse. Execution ignores their imaginary components.

```cpp
hipfftHandle forward{}, inverse{};
hipfftPlan1d(&forward, 1024, HIPFFT_R2C, 4);
hipfftPlan1d(&inverse, 1024, HIPFFT_C2R, 4);
hipfftSetStream(forward, stream);
hipfftSetStream(inverse, stream);
hipfftExecR2C(forward, samples, bins);
hipfftExecC2R(inverse, bins, samples);
hipStreamSynchronize(stream);
hipfftDestroy(forward);
hipfftDestroy(inverse);
```

For this out-of-place example, allocate 4096 `hipfftReal` samples and
2052 `hipfftComplex` bins. The result is 1024 times the original samples.
The CUDA names are `cufftReal`, `CUFFT_R2C`, `CUFFT_C2R`, `cufftExecR2C`
and `cufftExecC2R`.

For in-place execution, pass the same address for both arguments with the
appropriate pointer types. Allocate `2 * (N / 2 + 1)` floats **per batch**,
aligned for `hipfftComplex`. Each row begins at this padded stride, including
the inverse output. Only the first `N` floats of a real row carry samples.
In the example this means 1026 floats per row, or 4104 floats in total.
Separate arrays require no padding. Partial overlaps are rejected.

For even lengths the GPU pairs even and odd samples into one complex
sequence of length `N / 2` and runs the existing radix-2 butterflies. One
lane owns each mirrored frequency pair during conversion, allowing in-place
updates. The inverse doubles the reconstructed packed spectrum to preserve
the unnormalized length-`N` scaling. Length one uses a direct conversion.
No extra scratch allocation is required.

## Limits and checks

The shader indexes interleaved floats with 32-bit offsets. The plan rejects
more than 2,147,483,647 complex values across all batches. Device storage
buffer limits may be lower. The same count limit applies to the real
samples of a real plan. Other precisions, arbitrary user-specified strides,
multidimensional real transforms and ranks above two are outside this subset.

The `fft` test checks both directions against an independent double-precision
CPU DFT at lengths 1, 2, 8, 64 and 512 and on non-square matrices up to
32 by 16. It also checks buffer boundaries,
preservation of out-of-place input, invalid sizes and a 1024-point round trip
using two allocations.

[The real FFT test](../tests/real_fft.cpp) checks forward and inverse
transforms independently against double-precision CPU sums and verifies a
queued round trip. It covers padded in-place and compact out-of-place batches
at lengths 1, 2, 4, 8, 32, 256 and 512.
