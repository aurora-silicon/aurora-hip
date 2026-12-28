# Persistent NumPy arrays on Vulkan

[aurora_array](../python/aurora_array.py) exposes a coherent Aurora HIP
allocation as a writable NumPy array. Host code and hipBLAS use the same
memory. Allocate each input and output once and reuse them across launches.
This requires NumPy and the shared Aurora runtime and hipBLAS libraries.
PyTorch is optional.

```sh
cmake -S . -B build-shared -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-shared --target aurora_hipblas --parallel 3
export PYTHONPATH="$PWD/python"
python3 -B tests/test_array.py
```

Set `AURORA_HIP_BUILD_DIR` to select a different shared library directory
before the first allocation. `available, total = ar.mem_get_info()`
reports the [estimated available memory and heap capacity](runtime.md#device-queries)
in bytes. A single buffer can have a lower size limit.

## Queue two products into one output

```python
import numpy as np
import aurora_array as ar

with ar.Array((3, 5)) as a, ar.Array((5, 2)) as b, ar.Array((3, 2)) as out:
    a.numpy()[:] = np.arange(15, dtype=np.float32).reshape(3, 5)
    b.numpy().fill(1.0)
    result = out.numpy()
    ar.gemm(a, b, out)
    ar.gemm(a, b, out, alpha=0.5, beta=1)
    ar.synchronize()
    np.testing.assert_array_equal(result, [[15, 15], [52.5, 52.5], [90, 90]])
```

The first assignment copies the host values into the mapping. Both GEMMs
use those addresses directly, with no upload, download or output allocation.
The second call reads the first result on the GPU. NumPy operations on
`result` run on the CPU.

## Lifetime and synchronization

- `Array(shape, dtype=np.float32)` allocates uninitialized row-major storage
  with `hipMallocManaged`. Use positive dimensions, at most 2,147,483,647
  elements and a total allocation within the device's storage buffer limit.
  Supported types are native float16, float32, complex64, int32 and uint32.
- `array.numpy()` returns a zero-copy CPU view and does not wait. **Call
  `ar.synchronize()` before reading or writing any array used by queued
  GPU work.** Synchronization waits for the whole device. Do not mutate
  arrays or close them concurrently with submission.
- Leaving a context or calling `array.close()` waits and closes the wrapper.
  Repeated closure is safe. Previously exported NumPy views and slices
  retain their allocation owner. The mapping is freed when the last
  reference disappears. A retained view therefore keeps device memory in
  use. Deleting a wrapper without closing it is not a synchronization point.
  Bare integer addresses do not keep the owner alive.
- Pass the `Array` wrapper to hipBLAS operations. NumPy views, including
  transposes and slices, are for CPU access. Each calling thread reuses
  its own hipBLAS handle on the default stream.

## Matrix and vector operations

`gemm(a, b, out, *, alpha=1, beta=0, transpose_a=False, transpose_b=False, adjoint_a=False, adjoint_b=False)`
queues `out = alpha * op(a) @ op(b) + beta * out` and returns `out`.
Use a common dtype and either three matrices or three rank-three arrays
with equal batch counts. Batches use strided batched GEMM and transpose
flags apply to the last two dimensions. The output must
be distinct from both inputs. The transpose flags change indexing without
materializing a transpose. Zero beta ignores the previous output.

FP32 calls use `hipblasSgemm`. FP16 calls use `hipblasHgemm` with binary16
coefficients, FP32 accumulation and binary16 output. Check `ar.has_half()`
before requesting HGEMM. An unsupported call raises an error.

### Matrix-vector products

`gemv(a, x, out, *, transpose=False, adjoint=False, alpha=1, beta=0)` queues
`out = alpha * op(a) @ x + beta * out`. For a row-major matrix of shape
`(m, n)`, supply vectors of shape `(n,)` and `(m,)`. Set `transpose=True`
to swap the required vector lengths and multiply by `a.T`. Set
`adjoint=True` to multiply by `a.conj().T` with the same swapped lengths.
Choose at most one flag. For real or complex FP32 batches, add the same
leading dimension to the output and either or both inputs. An input with
no batch dimension is shared using a zero stride. For example, a matrix
of shape `(m, n)` and vectors of shape `(b, n)` produce `(b, m)`. When both
inputs have a batch dimension the two batch sizes must match.

A single matrix and both vectors may also use `np.complex64` with complex
alpha and beta. Normal and transposed products use `hipblasCgemv`. For the
adjoint, BLAS sees the row-major storage as `B = a.T`. The bridge uses one
row of `hipblasCgemm` to compute `x.T @ B.conj().T` directly into the output.
Normal and transposed complex batches use `hipblasCgemvStridedBatched`.
The adjoint uses `hipblasCgemmStridedBatched`. No conjugated copy is needed.

Run `PYTHONPATH=python python3 -B examples/complex_beam.py` to simulate a
37-sensor linear array. Five graph replays synthesize incoming waves and
use the adjoint to steer 121 beams. A direct FP64 phase sum checks every
complex amplitude and the example verifies each peak direction.

Run `PYTHONPATH=python python3 -B examples/complex_radar.py` to estimate
ranges in four independent radar looks. Each look uses a different chirp
and an echo matrix with 129 time samples and 89 possible delays. Each of
six frames changes the target positions, phases and receiver noise. One
captured batched product adds echoes to the noise with `beta=1`. A second
uses `adjoint=True` to correlate the echoes with all delayed chirps. NumPy
checks every complex sample and delay bin by direct convolution and
correlation in complex128. The example checks the strongest peaks against
the simulated delays and prints ranges using the round-trip travel time
at a 10 MHz sample rate.

`symv(a, x, out, *, upper=False, alpha=1, beta=0)` uses the same update
with one symmetric `(n, n)` matrix and two length-n vectors. By default
it reads the lower triangle including the diagonal and reflects it across
the diagonal. Select `upper=True` to read the upper triangle instead.
The unused half can remain uninitialized.

`symv` requires FP32 arrays. Both operations return the supplied `out`,
which must be distinct from the inputs. A zero beta ignores the previous output.
Capture records the scalar values and the existing mapped addresses.
These calls use hipBLAS directly without allocating transposed matrices
or expanding a symmetric matrix.

```python
with ar.Array((3, 5)) as a, ar.Array(5) as x, ar.Array(3) as out:
    a.numpy()[:] = np.arange(15, dtype=np.float32).reshape(3, 5)
    x.numpy().fill(1)
    ar.gemv(a, x, out, alpha=0.5)
    ar.synchronize()
    np.testing.assert_array_equal(out.numpy(), [5, 17.5, 30])
```

### Outer product updates

`ar.ger(x, y, out, *, alpha=1, conjugate=False)` adds `alpha * outer(x, y)`
to an initialized row-major matrix and returns `out`. For vectors of length
`m` and `n`, supply a distinct output of shape `(m, n)`. All three arrays
must use the same dtype, either `float32` or `complex64`.

As with `ar.dot`, `conjugate=True` conjugates the **first** vector. For complex
data the update is `out[i,j] += alpha * conj(x[i]) * y[j]`. The bridge
updates the transposed BLAS view with the vectors in reverse order, so
`hipblasCgerc` conjugates `x`. The unconjugated path uses `hipblasCgeru`.
Both flags give the same `hipblasSger` update for real data. No temporary
matrix or conjugated vector is needed. Replaying a captured update adds
to the current output, so zero it before starting a fresh accumulation.

Run `PYTHONPATH=python python3 -B examples/complex_channel.py` to estimate a
channel between 13 transmitters and nine receivers. Each graph replay
accumulates eight pairs of pilot and received vectors and predicts a new
symbol's response with a matrix-vector product. The example checks each
partial result against a complex128 matrix product and the final estimate
against an independent NumPy least-squares solve over all 48 pilots.

### Hermitian covariance updates

`ar.her(x, out, *, upper=False, alpha=1)` adds
`alpha * conj(x[i]) * x[j]` to the selected triangle of `out` and returns
`out`. Supply a `complex64` vector of length `n`, a row-major `complex64`
matrix of shape `(n, n)` and a real scale. Initialize the selected triangle
before accumulation. The default updates the lower triangle including the
diagonal. Use `upper=True` to update the upper triangle. A nonzero update
ignores the imaginary diagonal on input and sets it to zero on output.
The opposite triangle stays untouched.

**The first index is conjugated.** With observations stored as rows of
`X`, accumulating each row with unit scale produces the selected triangle
of `X.conj().T @ X`. The column-major `hipblasCher` call sees `out.T` and
writes the opposite triangle in that view. To accumulate
`outer(x, x.conj())` instead, supply conjugated samples when filling the
mapped input vector. Graph replay uses the current vector and adds to the
existing matrix without allocating a conjugated copy.

`ar.hemv(a, x, out, *, upper=False, alpha=1, beta=0)` computes
`out = alpha * A @ x + beta * out` and returns `out`. Use a square
row-major `complex64` matrix, two matching `complex64` vectors and a
distinct output. The coefficients may be complex. Use the same `upper`
flag as `ar.her`. The kernel reads the selected triangle, ignores imaginary
diagonal entries and reconstructs the opposite triangle by conjugation.
With zero beta the output can be uninitialized. To batch products,
add a leading batch dimension to either input or both. The unbatched
input is shared across all products. The output shape is then
`(batch, n)`, and two batched inputs must have the same batch size.

`ar.row_dot(x, y, out, conjugate=False)` reduces each pair of rows of
two equally shaped `float32` or `complex64` matrices into a vector of
the same dtype. Set `conjugate=True` to conjugate the first matrix.
The operation keeps results on the device and supports graph capture.

The row-major entry point of the `hipblasChemv` kernel handles both the
triangle swap and the off-diagonal conjugation. This computes the logical
matrix product without expanding the matrix or modifying the input vector.

Run `PYTHONPATH=python python3 -B examples/complex_covariance.py` to
accumulate 64 centered observations from 33 sensors in eight graph replays.
A second graph broadcasts the stored lower triangle across 121 steering
vectors with one `ar.hemv` call. A single `ar.row_dot` call computes
all powers before the host reads the spectrum. NumPy checks the partial covariances
in complex128 and verifies the spectrum independently from the variance
of the projected original signals.

### Banded matrix-vector products

`ar.gbmv(bands, x, out, *, rows, lower, upper, transpose=False, alpha=1, beta=0)`
queues `out = alpha * op(A) @ x + beta * out` and returns `out`. Use FP32
arrays and a separate output vector. Store a logical `(rows, cols)` matrix
in a row-major array of shape `(cols, lda)`. Each mapped row holds one
column of A. Set `lower` and `upper` to the number of diagonals below
and above the main diagonal. Use `lda >= lower + upper + 1`.

Store `A[i, j]` at `bands[j, upper + i - j]` whenever
`-upper <= i - j <= lower`. The main diagonal occupies `bands[:, upper]`.
Entries beyond the band are implicitly zero. Slots outside the logical
matrix and extra padding are ignored.

For example, the following storage represents the three rows
`[1, 2, 0, 0]`, `[3, 4, 5, 0]` and `[0, 6, 7, 8]`.

```python
with ar.Array((4, 3)) as bands, ar.Array(4) as x, ar.Array(3) as out:
    bands.numpy()[:] = [[np.nan, 1, 3], [2, 4, 6], [5, 7, np.nan], [8, np.nan, np.nan]]
    x.numpy().fill(1)
    ar.gbmv(bands, x, out, rows=3, lower=1, upper=1)
    ar.synchronize()
    np.testing.assert_array_equal(out.numpy(), [3, 12, 21])
```

Set `transpose=True` to multiply by A.T using the same packed data and
bandwidths. In that case supply a length-`rows` input and length-`cols`
output. Graph replay uses the current mapped data and the coefficients
specified during capture. No dense matrix is allocated.

#### Smoothing a signal with a captured iteration

Run `PYTHONPATH=python python3 -B examples/banded.py` with the shared
runtime and hipBLAS libraries. The [banded example](../examples/banded.py)
smooths 257 noisy samples and reuses the same graph on a second trace
with a known jump. It minimizes

```text
||x - data||² + 1.5 ||D x||²
```

Here `D x` contains weighted differences between adjacent samples. A zero
weight at the jump lets the two sides vary independently. The rectangular
operator D needs two stored diagonals. Each replay computes one Richardson
iteration with step size 0.25. Two `gbmv` calls apply D and its transpose,
then `axpy` adds the data term. The iteration keeps the estimate and
differences on the GPU and never forms the normal matrix.

After 56 replays per trace, the example compares the estimate against an
independent FP64 tridiagonal solve, checks the maximum absolute residual
of the normal equations and verifies that smoothing reduced the root mean
square error relative to the clean signal.

### Packed symmetric matrices

`ar.spr(x, packed, *, upper=False, alpha=1)` adds `alpha * outer(x, x)` to
the stored triangle. `ar.spr2(x, y, packed, *, upper=False, alpha=1)` adds
`alpha * (outer(x, y) + outer(y, x))` for two equal-length vectors. Both
return `packed`. Initialize the array before the first update.

`ar.spmv(packed, x, out, *, upper=False, alpha=1, beta=0)`
uses symmetry to compute `out = alpha * A @ x + beta * out` and returns
`out`. All arrays must be one-dimensional FP32. The output of each
operation must be distinct from its inputs.

For length-`n` vectors, store exactly `n*(n+1)//2` elements in BLAS column
order. The lower layout concatenates `A[j:, j]` for increasing `j`.
The upper layout concatenates `A[:j+1, j]`. For example, a 3×3 symmetric
matrix has lower packing `[a00, a10, a20, a11, a21, a22]` and upper packing
`[a00, a01, a11, a02, a12, a22]`. Use the same triangle for all operations.

Run `PYTHONPATH=python python3 -B examples/packed_covariance.py` to accumulate
sample covariance from 96 observations of 65 sensors. Each graph replay adds
eight centered observations to the same packed matrix and applies it to a
new direction. NumPy checks every product in FP64, the final packed entries
against `np.cov`, and the projected variance against the original signals.

Run `PYTHONPATH=python python3 -B examples/packed_cross.py` to measure
lag-one covariance as a signal travels across 49 sensors. Each replay adds
eight pairs of centered readings with `spr2` and applies the accumulated
matrix to a spatial cosine mode with `spmv`. The update scale is
`1 / (2 * (pairs - 1))` because the matrix averages both time directions.
NumPy checks the packed upper triangle and product after each replay, then
computes the covariance directly from the projected time series in FP64.

### Packed triangular products and solves

`ar.tpmv(packed, x, *, upper=False, transpose=False, unit=False)` replaces
`x` with `op(A) @ x`. With the same arguments, `ar.tpsv` solves
`op(A) @ result = x` in place. Both return `x`. Use distinct one-dimensional
FP32 arrays with `n*(n+1)//2` packed entries for a length-`n` vector.

Use the [packed column order](#packed-symmetric-matrices) above. The opposite
triangle is zero. Keep the packing and `upper` flag unchanged when applying
the transpose with `transpose=True`. With `unit=True`, include diagonal
slots in the packed array but leave their contents unspecified. The operations
assume ones there. For a non-unit solve supply nonzero diagonal entries.

Run `PYTHONPATH=python python3 -B examples/packed_solve.py` to fit six ridge
regressions with a shared design matrix. NumPy computes the augmented QR
factorization and projects the right-hand sides in FP64. Each graph replay
solves for one coefficient vector with the packed upper factor and multiplies
it back to check the projected target. A separate FP64 least-squares solve
checks all coefficients.

### Symmetric banded matrix-vector products

`ar.sbmv(bands, x, out, *, bandwidth, upper=False, alpha=1, beta=0)`
computes `out = alpha * A @ x + beta * out` for a symmetric FP32 matrix
and returns `out`. Use separate length-n vectors for `x` and `out`.
For bandwidth k, supply an FP32 array of shape `(n, lda)` with
`lda >= k + 1`. Each mapped row stores one BLAS column. Store only one
triangle and include the main diagonal.

| Triangle | Stored entry | Main diagonal |
| --- | --- | --- |
| Lower (default) | `bands[j, i - j] = A[i, j]` for `0 <= i - j <= k` | `bands[:, 0]` |
| Upper | `bands[j, k + i - j] = A[i, j]` for `0 <= j - i <= k` | `bands[:, k]` |

The kernel reflects the selected entries across the diagonal and ignores
unused corner and padding slots. Fill zeros for any missing entries
inside the declared band. Bandwidth zero represents a diagonal matrix.

#### Heat diffusion on an insulated plate

Run `PYTHONPATH=python python3 -B examples/banded_heat.py` with the shared
runtime and hipBLAS libraries. The [heat example](../examples/banded_heat.py)
flattens a 23 × 17 grid into 391 temperatures. Horizontal neighbors are
one position apart and vertical neighbors are 17 positions apart. The
lower band stores the update coefficients in 18 slots per column.
Boundary cells exchange heat only with neighbors inside the plate.

The captured graph advances two time steps, alternating between two
mapped vectors. The example changes the diffusion coefficients and
reuses the same graph. At 2, 16 and 64 steps it checks the FP32 field
against an independent FP64 prediction based on discrete cosine modes.
It also verifies that mean temperature is conserved and temperature
contrast decreases.

### Triangular band products and solves

`ar.tbmv(bands, x, *, bandwidth=k, upper=False, transpose=False, unit=False)`
overwrites the FP32 vector `x` with `op(A) @ x`. With the same arguments,
`ar.tbsv` replaces the right-hand side with the solution to `op(A) @ result = x`.
Both return `x`. Supply a nonsingular matrix for the solve.

Use an FP32 array of shape `(n, lda)` for a length-`n` vector with
`0 <= k < lda`. Each mapped row holds one BLAS column. For lower storage put
`A[i,j]` in `bands[j,i-j]` for `0 <= i-j <= k`. For upper storage put it in
`bands[j,k+i-j]` for `0 <= j-i <= k`. The diagonal occupies slot zero or
slot `k`, respectively. Setting `unit=True` assumes ones without reading those
slots. Setting `transpose=True` applies the transpose without changing the
packing. For graph replay, synchronize before refilling the vector or bands.

Run `PYTHONPATH=python python3 -B examples/banded_cholesky.py` to solve for the
deflection of a beam on an elastic foundation under six moving point loads.
The host computes a three-diagonal Cholesky factor in FP64. Each replay uses
two FP32 band solves to obtain the displacement and two band products to
reconstruct the load. An independent dense FP64 solve checks displacement,
and the original stiffness matrix checks the residual.

### Row and column scaling

`ar.dgmm(a, x, out, *, left=True)` applies a diagonal matrix without
materializing it. Supply an FP32 matrix of shape `(m, n)`, an FP32 vector
and an FP32 output of the same shape as the matrix. The call returns
`out`. Use `out=a` to scale in place.

| Setting | Vector length | NumPy equivalent |
| --- | --- | --- |
| `left=True` | m | `a * x[:, None]` |
| `left=False` | n | `a * x[None, :]` |

A length-one vector scales every element by the same mapped value.
Graph replay reads the current vector contents, so the scales can change
between launches without recording a new graph.

```python
with ar.Array((2, 3)) as a, ar.Array(2) as rows, ar.Array(3) as cols:
    a.numpy()[:] = [[1, 2, 3], [4, 5, 6]]
    rows.numpy()[:] = [2, -1]
    cols.numpy()[:] = [0.5, 0, 3]
    ar.dgmm(a, rows, a)
    ar.dgmm(a, cols, a, left=False)
    ar.synchronize()
    np.testing.assert_array_equal(a.numpy(), [[1, 0, 18], [-2, 0, -18]])
```

### Symmetric matrix products

`ar.symm(a, b, out, left=True, upper=False, alpha=1, beta=0)` computes
`alpha * a @ b + beta * out` or, with `left=False`,
`alpha * b @ a + beta * out`. Store only the selected triangle of the
square FP32 matrix `a`. The operation reflects the other triangle while
reading. Supply separate FP32 matrices of identical shape for `b` and
`out`. Host coefficients are copied during capture.

### In-place triangular vector operations

`ar.trmv(a, x, *, upper=False, transpose=False, unit=False)` replaces
`x` with `op(A) @ x`. The matching `ar.trsv(a, x, *, upper=False,
transpose=False, unit=False)` solves `op(A) @ solution = x` and writes
the solution into `x`. Both return the original vector wrapper. Supply
a square FP32 matrix and a one-dimensional FP32 vector of matching length.

Choose the lower triangle by default or set `upper=True`. Selection
refers to the stored matrix before any transpose. Set `transpose=True`
to apply its transpose, or `unit=True` to assume a diagonal of ones
without reading it. For a non-unit solve, supply nonzero diagonal entries.
The solver does not check for singularity.

```python
with ar.Array((2, 2)) as a, ar.Array(2) as x:
    a.numpy()[:] = [[2, np.nan], [1, 3]]
    x.numpy()[:] = [2, 1]
    ar.trmv(a, x)
    ar.synchronize()
    np.testing.assert_array_equal(x.numpy(), [4, 5])
    ar.trsv(a, x)
    ar.synchronize()
    np.testing.assert_allclose(x.numpy(), [2, 1])
```

Both calls support graph capture. Replay reads the current matrix and
vector, so reset the vector before replay to start from a fresh input.
Use [`ar.trsm`](#in-place-triangular-solves) for multiple right-hand sides
or a solve with a scaling coefficient.

### Triangular matrix products

`ar.trmm(a, b, out, *, upper=False, left=True, transpose=False, unit=False, alpha=1)`
multiplies a dense matrix by a triangular matrix and returns `out`.
Use FP32 matrices with matching shapes for `b` and `out`. For an in-place
product pass `b` itself as `out`. The kernel traverses each row or column
in dependency order without a temporary allocation. A distinct output
allows independent invocations for every element. Keep `a` separate from
the output in both cases.

| For B of shape (M, N) | Shape of A | Result |
| --- | --- | --- |
| `left=True` | (M, M) | `alpha * (op(A) @ B)` |
| `left=False` | (N, N) | `alpha * (B @ op(A))` |

The default reads the lower triangle. Set `upper=True` for the upper
triangle. The selection applies to stored A before `transpose=True`
transposes the triangular matrix. With `unit=True` the operation uses
ones on the diagonal and ignores the stored diagonal entries. The
operation captures the scalar and flags by value and reads the current
matrix contents on each graph replay.

```python
with ar.Array((2, 2)) as a, ar.Array((2, 3)) as b, ar.Array((2, 3)) as out:
    a.numpy()[:] = [[2, np.nan], [1, 3]]
    b.numpy()[:] = [[1, 2, 3], [4, 5, 6]]
    ar.trmm(a, b, out)
    ar.synchronize()
    np.testing.assert_array_equal(out.numpy(), [[2, 4, 6], [13, 17, 21]])
```

## In-place triangular solves

`ar.trsm(a, b, *, upper=False, left=True, transpose=False, unit=False, alpha=1)`
queues a triangular solve with FP32 arrays and returns `b`. It overwrites
the original right-hand side with the solution X and leaves A unchanged.
Use a square N × N coefficient matrix and a distinct right-hand side.

| Setting | Equation | Shape of b |
| --- | --- | --- |
| `left=True` | `op(A) @ X = alpha * B` | `(N,)` or `(N, K)` |
| `left=False` | `X @ op(A) = alpha * B` | `(N,)` or `(K, N)` |

Select the stored triangle with `upper` before applying `transpose`.
The default uses the lower triangle. With `unit=True` every diagonal
element is implicitly one and the stored diagonal is ignored. Otherwise
supply nonzero diagonal entries. hipBLAS does not report singular pivots.

```python
with ar.Array((2, 2)) as a, ar.Array(2) as b:
    a.numpy()[:] = [[2, np.nan], [1, 3]]
    b.numpy()[:] = [4, 5]
    ar.trsm(a, b)
    ar.synchronize()
    np.testing.assert_allclose(b.numpy(), [2, 1])
```

Graph capture records the scalar and solve options. Supply fresh
right-hand sides before each replay. The call uses `hipblasStrsm`
directly and requires no hipSOLVER library.

### Vector operations

Level 1 calls flatten real or complex FP32 arrays in row-major order with unit increments.
Paired arrays must have equal shapes and types. Updates queue on the GPU. Scalar
reductions wait for their result and return a Python float or complex number.

| Python call | hipBLAS operation | Result |
| --- | --- | --- |
| `copy(x, y)` | Scopy | Copy x into y and return y |
| `swap(x, y)` | Sswap | Exchange contents |
| `scal(alpha, x)` | Sscal, Cscal | Scale x in place and return x |
| `axpy(alpha, x, y)` | Saxpy, Caxpy | Add alpha times x into y and return y |
| `dot(x, y, conjugate=False)` | Sdot, Cdotu, Cdotc | Optionally conjugate the first input |
| `asum(x)` | Sasum | Sum of absolute values |
| `nrm2(x)` | Snrm2, Scnrm2 | Euclidean norm |

[The tests](../tests/test_array.py) check these results against NumPy,
verify the mapped addresses passed to both GEMM entry points, and retain
views across wrapper closure and deletion.

## Sharing and replay

`np.from_dlpack(array)` and `torch.from_dlpack(array)` share the CPU
mapping. Export waits for pending GPU work. The consumer retains the
allocation and reports a CPU device. Synchronize again before accessing
that view after later submissions. In addition to the floating point
types, mapped arrays support native int32 and uint32 for custom kernels.

```python
with ar.capture() as graph:
    ar.gemm(a, b, out)
    ar.scal(0.5, out)
try:
    for batch in batches:
        a.numpy()[:] = batch
        graph.replay()
        ar.synchronize()
        consume(out.numpy())
finally:
    graph.close()
```

Capture records GPU operations without executing them. Allocate arrays
before capture, avoid nested captures and keep host reads, scalar
reductions and waits outside the block. Replay uses the default stream.
The executable retains captured storage even if an intermediate array's
wrapper closes. Closing the graph releases those references.

During capture, `graph.position()` gives the next GPU command index.
After capture, inspect `graph.node_types`, query `graph.enabled(index)` or
call `graph.set_enabled(index_or_slice, bool)`. One library call can emit
several commands. Record a boundary during capture to select a whole
phase. Cloning copies the enable state and shares the underlying arrays.

```python
with ar.capture() as train:
    ar.gemm(x, w, y)
    boundary = train.position()
    ar.axpy(-rate, grad, w)
predict = train.clone()
try:
    predict.set_enabled(slice(boundary, None), False)
    predict.replay()
    ar.synchronize()
finally:
    predict.close()
    train.close()
```

The caller must preserve all data dependencies when skipping commands.
The [decoder](../examples/mapped_decoder.py) checks that a forward-only
clone leaves weights and input gradients untouched before training with
the original graph.

Export a finished capture with `graph.write_dot("steps.dot", parameters=True)`.
The DOT file describes the original operations and dependencies, including
shared child graphs. Disabling a node for replay leaves that file unchanged.
By default only node kinds, available kernel names and topology are written.
Set `handles=True` only when the file can contain process addresses.

Use `ar.sequence(first, second, first)` to snapshot fully enabled graphs
as child nodes, in order, with independent lifetimes. The resulting graph
retains the same backing arrays. Child wrappers may close immediately.
Sequences can be nested or cloned. Individual child nodes cannot be
disabled. To avoid silently losing executable-specific enable settings,
composition rejects a child with disabled nodes.

## Sparse products

Build the shared `aurora_hipsparse` target as well as hipBLAS.
Import the mapped operations with `from aurora_sparse import csr, sampled`.

```python
with ar.capture() as graph:
    csr(offsets, columns, values, features, aggregated)
    ar.gemm(aggregated, weights, result)
graph.replay()
ar.synchronize()
graph.close()
```

`csr(offsets, columns, values, x, out, *, alpha=1, beta=0, base=0,
transpose_x=False)` queues `out = alpha * A @ op(x) + beta * out`.
Use rank-one int32 offsets and columns, flat FP32 values and either two
FP32 vectors or two row-major FP32 matrices for x and out. The dense
input matrix can be transposed. Set base to 1 for one-based indices.
For an entirely empty matrix, use None for both columns and values.

`sampled(offsets, columns, values, left, right, *, alpha=1, beta=0, base=0)`
updates and returns `values` in place. Use row-major FP32 matrices of shapes
`(M, K)` and `(N, K)` for an M × N CSR pattern. For each stored slot p at
row i and column j, the GPU computes
`values[p] = alpha * dot(left[i], right[j]) + beta * values[p]`.
It leaves the indices unchanged and skips reading old values when beta is
zero. Duplicate entries retain separate beta terms. You can capture
`sampled` followed by `csr` to apply the updated weights without allocating
an M × N dense product. The same index types, base and empty matrix
convention apply to both operations.

Supply valid [CSR indices](sparse.md) for every replay. Shape and dtype
checks happen on submission. Index contents are not read back for
validation. The graph retains mapped storage so changes to values are
visible on the next replay even after closing the temporary array.

## Complex products and FFTs

Use `np.complex64` for interleaved FP32 complex data. Complex GEMM accepts
complex alpha and beta. Set `adjoint_a=True` or `adjoint_b=True` for a
conjugate transpose. Each operand can have at most one of its transpose
and adjoint flags set. The adjoint of a real matrix is its transpose.

With the shared hipFFT target built, `from aurora_fft import fft` provides
`fft(x, out, *, inverse=False, dimensions=1)`. The last one, two or three axes
are transformed together, with preceding axes treated as batches. Use
power-of-two sizes. Inverses are unnormalized. Complex transforms allow
in-place operation. For real transforms use separate float32 and complex64
arrays. The complex array has final dimension `N // 2 + 1` for a real
width of N. See [hipFFT](fft.md) for Hermitian symmetry requirements.

```python
with ar.capture() as graph:
    fft(signals, spectra)
    ar.gemm(spectra, spectra, gram, adjoint_b=True, alpha=1 / signals.shape[-1])
graph.replay()
ar.synchronize()
graph.close()
```

The [mapped FFT tests](../tests/test_mapped_fft.py) replay complex products
and inverse real transforms after closing intermediate array wrappers.

## Mapped dense solves

The [mapped solver](../python/aurora_solver.py) uses row-major FP32
arrays. Factorization updates only the requested triangle of a square
matrix of order at most 256. Supply one mapped int32 element for the
one-based failed pivot, or zero for success. Synchronize before reading
the status or the solution.

```python
import numpy as np
import aurora_array as ar
from aurora_solver import cholesky, cholesky_solve

with ar.Array((2, 2)) as a, ar.Array(2) as b, ar.Array(1, np.int32) as info:
    a.numpy()[:] = [[4, 2], [2, 3]]
    b.numpy()[:] = [8, 8]
    cholesky(a, info)
    ar.synchronize()
    if info.numpy()[0]:
        raise ValueError('factorization failed')
    cholesky_solve(a, b)
    ar.synchronize()
    np.testing.assert_allclose(b.numpy(), [1, 2], atol=1.e-6)
```

For multiple right-hand sides, use an N × K array. Two hipBLAS
triangular solves overwrite the right-hand side while retaining the
factor. The existing `aurora_solver.triangular` name is an alias for
[`ar.trsm`](#in-place-triangular-solves).

Graph replay executes the entire captured sequence. Only capture the
factor and solve together for known positive definite systems. Refresh
both inputs before each replay and discard the result on a failed pivot.
See the [replay tests](../tests/test_mapped_solver.py) for both triangles.

## Reusing a pivoted LU factor

`aurora_solver.lu_factor(a, pivots, info)` overwrites a square row-major
FP32 matrix of order N up to 256. Allocate N int32 pivots and one int32
status. The column-major solver sees the transpose of A. The mapped
array therefore holds the transpose of its packed factors and pivots
refer to the rows of Aᵀ. Keep both arrays intact for subsequent solves.

`lu_solve(a, pivots, b, info)` solves A x = b, with one right-hand side
per **row** of b. Use a length-N vector or a K × N array. Set
`transpose=True` to solve Aᵀ x = b. This layout keeps all state mapped
without a packing pass and differs from the Cholesky helper's N × K
right-hand side layout.

Synchronize and check the factor status before solving. A positive
integer identifies a zero pivot. For known nonsingular inputs, graph
capture can combine a factorization and several solves. Supply distinct
status buffers and check each after synchronization. The
[mapped tests](../tests/test_mapped_solver.py) replay three systems
whose permutations require different pivots.

## Stable pair sorting

`aurora_sort.sort_pairs(keys, values, sorted_keys, sorted_values)`
queues a stable ascending sort on four distinct mapped vectors of equal
length. Use matching input and output dtypes for keys and for values.
Each can independently be int32, uint32 or float32. Use
`descending=True` for reverse ordering. Integer keys accept an inclusive
`begin` bit and exclusive `end` bit. Float keys require the full range.
See [rocPRIM](scan.md) for signed zero and NaN ordering.

The thread context retains reusable scratch for ordinary calls. Captured
calls allocate separate workspace retained by the graph. Synchronize
before inspecting outputs. The [mapped tests](../tests/test_mapped_sort.py)
check permutations and replay with changing keys.

## Symmetric products and least squares

`ar.syr(x, out, upper=False, alpha=1)` adds the scaled outer product of
a vector with itself. `ar.syr2(x, y, out, upper=False, alpha=1)` adds
`alpha * (outer(x, y) + outer(y, x))`. Both take flat FP32 inputs,
update the selected triangle of a matching square FP32 matrix in place
and leave the other triangle unchanged. Captures reuse the arrays and
keep the scalar value from recording time.

`ar.syr2k(a, b, out, upper=False, transpose=False, alpha=1, beta=0)`
accepts two matching FP32 matrices or batches. For each pair it computes
`P = op(a) @ op(b).T` and writes `alpha * (P + P.T) + beta * out`
to the selected triangle. Both inputs follow the same transpose flag.
The operation queues a single strided batched dispatch.

`ar.syrk(a, out, upper=False, transpose=False, alpha=1, beta=0)` updates
the selected triangle of a mapped FP32 matrix. The update is
α A Aᵀ + β C, or α Aᵀ A + β C with `transpose=True`. The opposite triangle
retains its previous contents. Rank-three arrays use one strided batch
call with matching batch dimensions.

`aurora_solver.lstsq(at, b, out, qt, tau, info)` solves a full column rank
least-squares problem using QR. For A of shape (m, n), use n ≤ m ≤ 256.
The transposed layout lets hipSOLVER work on mapped storage directly.
Allocate separate FP32 buffers for Aᵀ, B, X, Qᵀ and the n reflector
coefficients. Supply two int32 status entries for factorization and Q
generation. Neither status tests numerical rank.

```python
from aurora_solver import lstsq

m, n = design.shape
p = targets.shape[1]
with ar.Array((n, m)) as at, ar.Array((m, p)) as b, ar.Array((n, p)) as x, \
     ar.Array((n, m)) as qt, ar.Array(n) as tau, ar.Array(2, np.int32) as info:
    with ar.capture() as graph:
        lstsq(at, b, x, qt, tau, info)
    at.numpy()[:] = design.T
    b.numpy()[:] = targets
    graph.replay()
    ar.synchronize()
    graph.close()
    assert not info.numpy().any()
    coefficients = x.numpy().copy()
```

Reload Aᵀ before every replay. After execution, the upper triangle of
`at.numpy().T[:n]` holds R. The solve reads that triangle with the original
leading dimension, so no separate packed copy of R is needed.

## Matrix addition and segmented sums

`ar.geam(a, b, out, alpha=1, beta=1, transpose_a=False, transpose_b=False)`
writes the weighted sum of two FP32 matrices. Transpose either input
independently. An untransposed input can also be the output.

`aurora_scan.scan_by_key(keys, values, out)` computes one prefix sum per
run of adjacent equal keys. With `initial=7`, for example, each run
starts with 7 and excludes the current input. Values and output can
be the same allocation. `reduce_by_key` writes one key and sum per run,
plus an integer count. It requires five distinct allocations. Provide
full-length output vectors and a one-element count.

To sum all values with the same key even if they are scattered, sort
before reducing. Both calls can be captured in one graph.

```python
from aurora_scan import reduce_by_key
from aurora_sort import sort_pairs

with ar.capture() as graph:
    sort_pairs(keys, values, ordered, payloads)
    reduce_by_key(ordered, payloads, unique, sums, count)
graph.replay()
ar.synchronize()
n = int(count.numpy()[0])
print(unique.numpy()[:n], sums.numpy()[:n])
graph.close()
```

Use signed or unsigned 32-bit integer keys and counts. Values can also
be FP32. Only the first n entries of each reduced output are defined.
The [mapped tests](../tests/test_mapped_scan.py) reuse this captured
graph with different keys and run counts. They check both totals and
keys against NumPy.

## Reproducible random fills

Build the shared `aurora_hiprand` target alongside `aurora_hipblas` to use
[aurora_rand](../python/aurora_rand.py). It submits Philox4x32-10 kernels
directly into existing mapped arrays. No PyTorch dependency is required.

```python
import aurora_array as ar
from aurora_rand import Generator

with Generator(seed=1234, offset=8192) as rng, ar.Array((64, 32)) as weights:
    rng.normal(weights, mean=0, stddev=0.02)
    ar.synchronize()
    print(weights.numpy()[0, :4])
```

Each method queues a fill and returns the supplied array. Use `words(out)`
for raw int32 or uint32 bit patterns and `uniform(out)` for float32 values
in (0, 1]. Both `normal(out, mean=0, stddev=1)` and
`lognormal(out, mean=0, stddev=1)` require an even total number of float32
elements. For log-normal samples the parameters describe the distribution
of the natural logarithm. Use finite FP32 parameters and nonnegative
standard deviation.

Seed and offset default to zero and accept unsigned 64-bit integers.
`set_offset(i)` moves to absolute word i. `set_seed(seed)` rewinds to the
configured offset. Each output consumes one word. See [hipRAND sequence
details](rand.md) for the counter layout and numerical limits.

Inside `ar.capture()` each fill advances the generator once. Replaying
the graph reproduces the captured samples even after the generator closes.
For fresh samples on every iteration, fill the input outside capture before
calling `graph.replay()`. Closing a generator releases its host state.
Call `ar.synchronize()` before reading results on the CPU.

Run `python3 -B tests/test_mapped_rand.py` with the shared libraries and
Python path configured as above.

## LayerNorm and RMSNorm

Use `aurora_norm.normalize(x, weight, out, rstd, eps=1.e-5)` to enqueue
RMSNorm. Supply both `bias=b` and `mean=m` for LayerNorm. All arrays are
FP32. The weight shape selects a trailing group of dimensions in x.
Bias has the weight shape and output has the input shape. Each statistic
uses a flat vector with one element per group. For a 7 × 3 × 103 input,
weights of shape (3, 103) produce seven statistics and weights of shape
(103,) produce 21. Use distinct buffers for all outputs. See the
[graph test](../tests/test_mapped_norm.py) for a chain with both operations.

## Cross-channel local response normalization

Use `aurora_norm.lrn(x, out)` for FP32 NCHW inference. For training pass
a separate workspace array of the same shape to `lrn(x, y, saved)` and
`lrn_backward(dy, x, y, dx, saved)`. See the
[LRN example](mapped_norm.md#cross-channel-local-response-normalization)
for window settings and gradient computation.

## Running the mapped suite on another Linux GPU

Build shared libraries for the destination architecture, then run
`tools/mapped-suite build-shared` on the build host. The resulting
`build-shared/mapped.tar` includes the libraries and Python tests. Extract
it in an empty temporary directory on the destination machine and run
`./run` there. The destination needs a compatible Vulkan driver, Python
and NumPy. It needs no HIP compiler, PyTorch or system library changes.
Remove the temporary directory after the checks.

See [normalization and activation gradients](mapped_norm.md) and the
[mapped attention guide](mapped_attention.md) for a complete captured
training step. The portable mapped suite runs the decoder after the
unit tests.
