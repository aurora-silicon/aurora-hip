# Complex and real FFTs

Include `<hipfft/hipfft.h>` and link `aurora_hipfft`. With the Aurora `hipcc`
driver, use `-lhipfft` for HIP or `<cufft.h>` and `-lcufft` for CUDA source
aliases. Plans support single-precision real and complex transforms
in one, two or three dimensions. Each dimension must be a positive power of two.
One-dimensional plans take a positive batch count.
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

## One-dimensional real transforms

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

## Two-dimensional real transforms

Use the original real dimensions for **both** plans. For an R × C input,
the stored spectrum has R rows and `C / 2 + 1` complex columns. The last
dimension is contiguous. A forward and inverse pair scales the samples
by R × C.

```cpp
hipfftHandle forward{}, inverse{};
hipfftPlan2d(&forward, 32, 16, HIPFFT_R2C);
hipfftPlan2d(&inverse, 32, 16, HIPFFT_C2R);
hipfftSetStream(forward, stream);
hipfftSetStream(inverse, stream);
hipfftExecR2C(forward, image, spectrum);
hipfftExecC2R(inverse, spectrum, image);
hipStreamSynchronize(stream);
hipfftDestroy(forward);
hipfftDestroy(inverse);
```

For separate buffers, allocate 512 floats for `image` and 288 complex
values for `spectrum` in this example. Both directions preserve a disjoint
input. For an in-place transform, use one complex-aligned allocation of
576 floats and pass the same address with the appropriate pointer types.
Each real row starts 18 floats after the previous row. Its first 16 floats
hold samples. The general in-place row stride is `2 * (C / 2 + 1)` floats.

For a real image, the complete spectrum satisfies
`X[u,v] = conj(X[(-u) mod R, (-v) mod C])`. If constructing an inverse
input directly, respect this symmetry within the first column and, for
even C, the Nyquist column. They may contain complex values. Only bins
that are their own partners must have zero imaginary component.

The forward operation transforms each real row and then each complex
column of the stored spectrum. An in-place inverse reverses those steps.
A compact out-of-place inverse instead reconstructs the spectrum of
paired even and odd samples directly in the output, using the opposite
frequency row for each missing bin. A single-column inverse uses the
nonnegative half of that column as a one-dimensional spectrum.

All steps enqueue GPU kernels on the chosen stream without allocating
scratch. Create the plans before stream capture. Captured kernels retain
their launch parameters, so plans can be destroyed after capture. Keep
input and output allocations live through the final replay.

## Three-dimensional transforms

Use `hipfftPlan3d(&plan, depth, height, width, type)` or `cufftPlan3d`
for a single volume. All three axes use power-of-two lengths and may be
one. Arrays are row-major with width contiguous. A forward and inverse
pair scales each element by `depth * height * width`.

| Type | Shape of input | Shape of output |
| --- | --- | --- |
| `HIPFFT_C2C` | D × H × W complex | D × H × W complex |
| `HIPFFT_R2C` | D × H × W real | D × H × (W/2 + 1) complex |
| `HIPFFT_C2R` | D × H × (W/2 + 1) complex | D × H × W real |

The complex transform runs along the width, height and depth axes using
strides 1, W and H × W. For real input, only the width axis is compressed.
Pad each in-place real row to `2 * (W / 2 + 1)` floats with integer
division. Separate real buffers use exactly W floats per row.

For example, these plans transform three 4 × 8 × 16 volumes. Each volume
contains 512 real samples and 288 stored complex bins.

```cpp
int dims[] = {4, 8, 16};
hipfftHandle forward{}, inverse{};
hipfftPlanMany(&forward, 3, dims, nullptr, 1, 512, nullptr, 1, 288, HIPFFT_R2C, 3);
hipfftPlanMany(&inverse, 3, dims, nullptr, 1, 288, nullptr, 1, 512, HIPFFT_C2R, 3);
hipfftSetStream(forward, stream);
hipfftSetStream(inverse, stream);
hipfftExecR2C(forward, samples, bins);
hipfftExecC2R(inverse, bins, restored);
hipStreamSynchronize(stream);
hipfftDestroy(forward);
hipfftDestroy(inverse);
```

For a real volume the full spectrum satisfies
`X[z,y,x] = conj(X[(-z) mod D, (-y) mod H, (-x) mod W])`.
Preserve that symmetry in the DC and Nyquist planes when supplying your
own inverse input. Out-of-place inverse transforms reconstruct the missing
partners in the destination, preserving the input spectrum. If W is one,
the spectrum already contains the full height axis. The kernel pairs samples
along the next nontrivial axis instead.

[The 3D FFT test](../tests/fft3.cpp) compares stored bins with a direct
three-dimensional DFT in double precision. It checks in-place and separate
buffers, compact batches, singleton axes, inverse scaling and repeated
graph launches with changing volumes.

## Limits and checks

The shader indexes interleaved floats with 32-bit offsets. The plan rejects
more than 2,147,483,647 complex values across all batches. Device storage
buffer limits may be lower. The same count limit applies to the real
samples of a real plan. Other precisions, arbitrary user-specified strides
and ranks above three are outside this subset.

The `fft` test checks both directions against an independent double-precision
CPU DFT at lengths 1, 2, 8, 64 and 512 and on non-square matrices up to
32 by 16. It also checks buffer boundaries,
preservation of out-of-place input, invalid sizes and a 1024-point round trip
using two allocations.

[The real FFT test](../tests/real_fft.cpp) checks forward and inverse
transforms independently against double-precision CPU sums and verifies a
queued round trip. It covers padded in-place and compact out-of-place batches
at lengths 1, 2, 4, 8, 32, 256 and 512.

[The 2D real FFT test](../tests/real_fft2.cpp) independently checks the
forward transform and an inverse with a synthesized Hermitian spectrum
against direct 2D CPU sums. It exercises both layouts, guard values, input
preservation and graph replay for shapes from 1 × 1 through 32 × 16.

## Composing transforms with complex BLAS

The [spectral example](../examples/spectral.cpp) uses a batched complex
FFT and passes the spectrum directly to `hipblasCgemm` on the same stream.
The two libraries share the `hipComplex` element type. The example compares
all 121 entries of a normalized Gram matrix with independently calculated
time-domain inner products using Parseval's identity.

## Multiple transforms per plan

`hipfftPlanMany` and `cufftPlanMany` support ranks one through three for
contiguous batches. Set both embedding pointers to null. Strides may
be zero or one. Distances may be zero or the compact number of elements
per transform in the corresponding input or output type. Noncanonical
distances, custom embeddings and higher ranks return an unsupported
status. In-place real transforms still require padded rows.

The spectral example transforms five independent real images and verifies
the complex phase of every bin from the location of each impulse. This
also checks that the inverse reconstruction uses the conjugate partner
in the same image.
