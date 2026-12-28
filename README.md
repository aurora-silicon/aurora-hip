# Aurora HIP

Run a subset of HIP compute programs on Apple Silicon Linux with Mesa
Borealis. Aurora HIP translates kernels into Vulkan compute shaders,
compiles the host program with a C++17 compiler and submits work through
the system Vulkan driver. The project is experimental. It implements a
source interface and its own module format. It cannot load AMD code
objects or run an existing ROCm PyTorch wheel.

[Complex HIP arithmetic](tests/complex_math.hip) and
[complex GEMV](tests/complex_gemv.cpp) support single-precision signal
processing. The [beamforming example](examples/complex_beam.py) captures
forward and adjoint products and checks five source angles against NumPy.
The [radar example](examples/complex_radar.py) applies four matched filters
to noisy simulated echoes and checks all 24 peak locations.

## First run

Use Linux with CMake 3.20+, a C++17 compiler, Python 3, glslc, Vulkan
headers and loader, and a Vulkan 1.1 compute device with coherent,
host-visible storage buffers. The examples run on the first compatible
compute queue. No ROCm installation or model files are needed.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 3
ctest --test-dir build --output-on-failure
./build/vector_add
./build/mlp
./build/attention
./build/attention_graph
./build/poisson
./build/diffusion
./build/heat3d
./build/receiver
./build/int4_search
./build/int8_conv
./build/transport
./build/spectral
./build/register_volume
./build/rocfft_volume
./build/rocblas_covariance
./build/pagerank
./build/intervals
./build/voxelize
./build/buckets
./build/normalize
./build/channel_gate
./build/token_norm
./build/noise
./build/restore
./build/recommend
./build/ridge
./build/least_squares
./build/trajectories
./build/assemble
./build/bf_projection  # requires 16-bit storage
tools/hipcc examples/vector_add.hip -o build/add
./build/add
```

[Vector addition](examples/vector_add.hip) verifies 10,007 elements,
including a partially occupied workgroup. The [training example](examples/mlp.hip)
uses matrix multiplies and handwritten kernels for forward propagation,
backpropagation and gradient updates. It compares the trained network's
probabilities with a double-precision CPU implementation.
[Periodic transport](examples/transport.hip) updates one captured kernel's
velocity and array slices for 73 queued launches. It checks every time
step against double-precision upwind advection.
The [attention example](docs/attention.md) checks tiled online softmax
with and without causal masking.
The [ridge regression example](examples/ridge.cpp) fits three targets with
one Cholesky factorization and checks the gradient in double precision.
The [least-squares example](examples/least_squares.cpp) fits three signals
using QR and checks the orthogonality of the resulting basis.
The [BF16 projection](examples/bf_projection.hip) multiplies token embeddings
by a synthetic weight matrix, then runs a HIP bias and ReLU kernel.

Install under a private prefix to try the driver from another project.

```sh
cmake --install build --prefix "$PWD/build/prefix"
export PATH="$PWD/build/prefix/bin:$PATH"
hipcc examples/mlp.hip -lhipblas -o build/train
./build/train
```

[Personalized PageRank](examples/pagerank.cpp) solves four directed graph
queries with one pivoted LU factorization. The [interval example](examples/intervals.hip)
compresses a sampled trace, scans run lengths and counts mismatches using
a block-wide vote. [Voxel grouping](examples/voxelize.hip) combines a
stable key-value sort with run counts and FP32 atomic accumulation.
[Bucket scatter](examples/buckets.hip) combines wrapping atomic counters,
a rocPRIM exclusive scan and two configured launches in one replayable
graph. It verifies each input appears exactly once in its assigned bin.
[Channel calibration](examples/normalize.cpp) compares spatial batch
normalization and inference with a double-precision CPU calculation.

[Trajectory reconstruction](examples/trajectories.cpp) fuses two sensor
streams and resets the running position at each track boundary.
[Sparse assembly](examples/assemble.cpp) sorts and sums graph Laplacian
contributions that share a matrix coordinate.

[Heat diffusion](examples/heat3d.hip) advances a 3D field with a seven-point
stencil, zero-temperature walls and two pitched volumes. A captured pair
of kernel launches alternates buffers for 24 steps. The CPU check uses
dense FP64 storage and verifies every interior cell.

[Volume registration](examples/register_volume.hip) locates a 3D translation
using real FFTs, a complex cross-spectrum kernel and complex scaling.
It checks every circular shift against a direct spatial calculation.

[Receiver gain control](examples/receiver.hip) combines a GPU reduction,
a CPU median calculation and a GPU gain adjustment in one replayable
graph. It checks 12 frames against a double-precision reference, including
silence, burst interference and a partial final block.

[INT4 search](examples/int4_search.hip) packs eight signed four-bit lanes
per word. It replays changing queries against 1,031 database rows and
checks every score against unpacked integer arithmetic. The
[channel estimator](examples/complex_channel.py) uses complex rank-one
updates to recover a simulated link from 48 pilot signals.
[INT8 convolution](examples/int8_conv.hip) uploads images and filters in
one batch, packs 13 channels into four words and checks every output.
[Complex covariance](examples/complex_covariance.py) estimates the
arrival angle of a wave from 64 snapshots of a 33-sensor array. It
evaluates 121 directions in a single graph replay.
[Power iteration](examples/power_iteration.cpp) recovers the strongest
of three Fourier modes from a Hermitian matrix stored by triangle.

## Supported paths

- [Driver](docs/driver.md) and [kernel language](docs/frontend.md).
  Enable optional Clang HIP validation with `AURORA_HIP_VALIDATE_CLANG=1`.
  This checks the kernel's syntax and selected conversions. Lowering
  still uses the project's restricted expression translator.
  [Bitfield operations](tests/bitops.hip) extract and insert unsigned
  fields using AMD HIP control-bit conventions.
  [Integer conversions](tests/conversions.hip) exercise four rounding
  directions between FP32 and signed or unsigned 32-bit integers.
- [Runtime](docs/runtime.md) for memory, launches, streams, events and
  runtime compilation. The [HIPRTC library client](tests/rtc_library.cpp)
  compiles two kernels, discovers their argument layouts and launches
  through both a kernel handle and a packed parameter buffer.
  [Batched copies](tests/batch_copy.cpp) move independent spans and
  padded 3D regions, including graph capture and replay.
  [Driver copies](tests/driver_volume.cpp) transfer pitched regions with
  independent plane strides. [Driver graph nodes](tests/driver_graph.cpp)
  support editing copy regions after instantiation.
  [Live capture](tests/capture_info.cpp) joins independent branches and
  extends an existing graph. [Generic nodes](tests/generic_node.hip)
  use tagged descriptors for graph construction and updates.
  [Embedded graphs](tests/child_view.cpp) expose nested nodes for edits
  while preserving earlier executable snapshots.
  [Host functions](tests/host_nodes.hip) run between kernels on streams
  and in captured graphs, including editable host nodes.
  [User objects](tests/user_objects.cpp) retain resources across clones,
  embedded graphs and pending GPU submissions.
  [Graph export](tests/graph_dot.hip) writes a DOT file with dependencies,
  nested graphs and optional launch parameters.
  [Managed memory](tests/managed.hip) supports CPU and device placement
  hints, batched prefetch requests and page-level attribute queries.
  [Stream-ordered allocation](tests/async_alloc.hip) shares temporary
  buffers between streams using events and reuses completed allocations.
  [Custom pools](tests/pools.cpp) provide independent allocation limits
  and lifetime tracking. [Shared FP32 atomics](tests/shared_atomic.hip)
  support block-local accumulation through dynamic aliases.
  [Shared FP32 tiles](tests/shared_tile.hip) support atomic addition and
  exchange at multidimensional indices.
  [Memory fences](tests/fences.hip) order workgroup and device memory
  accesses for peer reads and last-block publication.
  [Signed atomics](tests/shared_signed.hip) share storage with unsigned
  views while preserving signed comparisons and return values.
  The [reduction](tests/reduce.hip) uses static
  shared arrays, synchronization and integer atomic addition.
  [Integer atomic tests](tests/atomics.hip) also cover compare-and-swap,
  exchange, subtraction, min, max and bitwise updates.
- [hipBLAS](docs/blas.md) for real and complex FP32 vector operations, banded products,
  complex and Hermitian rank-one updates, strided batched GEMV,
  symmetric rank-k and rank-2k updates,
  matrix addition with optional transposes and triangular solves, plus FP16, BF16, FP32 and complex FP32 matrix products.
- [hipSOLVER](docs/solver.md) for FP32 Householder QR, Cholesky and pivoted LU
  with dimensions up to 256.
- [MIOpen](docs/miopen.md) for FP32 grouped convolutions, batch normalization, LayerNorm, RMSNorm, pooling, activations, softmax and their gradients.
- [rocPRIM](docs/scan.md) for stable radix sorts, segmented scans and reductions, selection,
  consecutive duplicate removal and run-length encoding.
- [hipCUB](docs/hipcub.md) for fourteen device algorithms backed by rocPRIM.
- [PyTorch bridge](docs/torch.md) for matrix multiplication, convolution, attention and gradients.
- [hipFFT](docs/fft.md) for batched 1D, 2D and 3D real and complex transforms
  with power-of-two dimensions.
- [rocFFT](docs/rocfft.md) for default-layout FP32 plans and
  [rocBLAS](docs/rocblas.md) for selected FP32 vector and matrix routines.
  These source adapters use Aurora's FFT and BLAS libraries.
- [hipRAND and rocRAND](docs/rand.md) for reproducible Philox initialization, including log-normal samples.
- [hipSPARSE](docs/sparse.md) for FP32 CSR products with dense vectors and matrices.
- [rocSPARSE](docs/rocsparse.md) for staged CSR products and v2 SpMV, and
  [rocSOLVER](docs/rocsolver.md) for selected FP32 factorizations and solves.
  See [signal restoration](examples/restore.cpp) and [sampled recommendations](examples/recommend.cpp).
- [Mapped NumPy arrays](docs/array.md) with DLPack export, graph replay and Triton launches.
  [Packed triangular solves](examples/packed_solve.py) fit six ridge
  regression targets using one QR factor.
  [Lag-one covariance](examples/packed_cross.py) uses packed symmetric
  rank-two updates to track a moving signal across 49 sensors.
  [Packed covariance](examples/packed_covariance.py) accumulates rank-one
  updates and checks projected variance against a dense FP64 reference.
  [Beam deflection](examples/banded_cholesky.py) solves six moving loads
  with a three-diagonal factor and checks reconstructed forces.
  [Heat diffusion](examples/banded_heat.py) applies a symmetric band
  operator to an insulated plate and checks its discrete cosine modes.
  [Banded smoothing](examples/banded.py) reuses two packed matrix products
  to suppress noise while preserving a known jump in the signal.
  The [least-squares sensitivity example](examples/mapped_sensitivity.py)
  checks how changing a sensor matrix affects the gradient.
  [Covariance whitening](examples/mapped_whitening.py) applies a symmetric
  matrix between two triangular solves for eleven signals in one graph.
  The [robust regression example](examples/mapped_robust.py) reweights five
  sensor channels with diagonal matrix products and solves by QR on each replay.
  [Matrix-normal sampling](examples/mapped_correlated.py) combines Philox noise,
  two Cholesky factorizations and triangular products on both sides.
  [Gaussian process sampling](examples/mapped_posterior.py) conditions a new
  measurement grid on 137 observations and checks each draw against FP64.
  The [mapped decoder](docs/mapped_attention.md) trains a causal transformer
  block with rotary embeddings and grouped-query attention on the GPU.
  [Incremental inference](docs/mapped_attention.md#incremental-inference) reuses a sliding KV cache across graph replays.
  Its [four-bit mode](docs/mapped_attention.md#four-bit-projections) consumes
  packed weights directly for all projections. The examples need NumPy and
  the shared libraries.

## Scope

This is a single-device implementation. It does not yet support general
C++ device code, vendor assembly, full ROCm
libraries, a general Triton backend or a PyTorch device backend. Device buffers and shaders are
trusted inputs. Keep accesses in bounds and verify new workloads against
an independent reference. The examples test correctness and make no
throughput claims.

## Optional compiler integrations

[PyTorch graph lowering](docs/torch.md) supports selected BF16, FP16, FP32 and
complex64 products, FFTs, FP32 dense solves, convolution, pooling, activations and
attention through `torch.compile` on CPU tensors. The training examples
compare a [convolution classifier](examples/train_conv.py),
[causal attention model](examples/train_attention.py),
[transformer decoder](examples/train_transformer.py),
[recommendation model](examples/train_recommend.py),
[Gaussian process](examples/train_gp.py),
[PageRank parameter fit](examples/train_pagerank.py),
[quantile fit](examples/train_quantiles.py),
[orthogonal subspace fit](examples/train_qr.py),
[motion calibration](examples/train_motion.py),
[variable-length classifier](examples/train_bags.py),
[shared frequency fit](examples/train_frequency.py),
[spectral filter](examples/train_spectral.py),
[3D diffusion fit](examples/train_volume.py) and
[sparse graph classifier](examples/train_graph.py) with eager PyTorch.
A [Triton adapter](docs/triton.md)
targets one-dimensional pointwise kernels and row reductions, including
[softmax](examples/triton_softmax.py). These optional checks can
use different Python environments.

```sh
cmake -S . -B build-shared -DBUILD_SHARED_LIBS=ON \
  -DAURORA_TORCH_PYTHON=/path/to/torch/bin/python \
  -DAURORA_NUMPY_PYTHON=/path/to/numpy/bin/python \
  -DAURORA_TRITON_PYTHON=/path/to/triton/bin/python
cmake --build build-shared --parallel 3
ctest --test-dir build-shared --output-on-failure
```

Omit any interpreter to skip its tests. These settings have no effect
on the interpreter used by the HIP frontend.

See the [validation record](docs/validation.md) for the tested revisions,
hardware, numerical checks and remaining gaps.
