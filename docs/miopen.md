# MIOpen neural network operations

Include `<miopen/miopen.h>` and link the installed CMake target
`AuroraHIP::miopen` or pass `-lMIOpen` or `-lmiopen` to Aurora's `hipcc`.
FP32 tensor operations, convolution, pooling, softmax, activations and
normalization run on the HIP stream associated with the MIOpen handle.

## Element-wise tensor operations

`miopenSetTensor(handle, desc, y, &value)` fills every element of a packed
FP32 tensor with a host float, overwriting the previous contents even if
they contain NaNs. `miopenScaleTensor(handle, desc, y, &factor)` multiplies
each element in place by a host float. Use a four-byte-aligned device
address with room for the full tensor. Both operations enqueue work on
the handle's stream. A captured graph retains the scalar values and device
addresses, so keep the storage alive through the last replay. The
[fill and scale test](../tests/tensor_fill.cpp) replays both operations
with changing input data and checks the surrounding guard values.

`miopenOpTensor` computes `C = op(alpha1 * A, alpha2 * B) + beta * C`.
Choose `miopenTensorOpAdd`, `miopenTensorOpMul`, `miopenTensorOpMin` or
`miopenTensorOpMax`. A and C must have the same packed NCHW shape.
Every dimension of B must equal the corresponding dimension of C or
be one. For example, a B descriptor of shape [1, 1, 1, W] applies the
same vector to every row. A [1, C, 1, 1] descriptor broadcasts a
separate scalar per channel.

`miopenTransformTensor` computes `Y = alpha * X + beta * Y` for matching
packed shapes. Both APIs accept host float coefficients. A zero beta
skips the read of the old destination. An output may reuse an input at
the same address and shape. Partial overlap and broadcasting from the
destination are rejected.

To copy between disjoint packed tensors, pass alpha 1 and beta 0 to
`miopenTransformTensor`. Aurora queues a device transfer that preserves
the FP32 bit patterns, including signed zeros, subnormals and NaN payloads.
The [transform test](../tests/transform_tensor.cpp) captures the copy and
an affine update in one graph and checks replay with new inputs.

For example, multiply each row by a weight vector and add a residual.
Here `d` describes the full tensor and `v` describes [1, 1, 1, W].

```cpp
const float one = 1, zero = 0;
auto rc = miopenOpTensor(handle, miopenTensorOpMul, &one, d, x,
                         &one, v, weight, &zero, d, y);
if (rc == miopenStatusSuccess)
    rc = miopenTransformTensor(handle, &one, d, residual, &one, d, y);
```

Both calls support graph capture. Replay uses the captured coefficient
values and reads current data at the captured device addresses. The
[tensor test](../tests/op_tensor.cpp) checks all 16 singleton-axis
patterns for all four operations and replays an in-place graph twice.

## Convolution setup

1. Create a handle with `miopenCreate` or `miopenCreateWithStream`. Change
   streams with `miopenSetStream`. The caller owns the stream.
2. Use `miopenCreateTensorDescriptor` and `miopenSet4dTensorDescriptor` to
   describe packed `miopenFloat` input `[N,C,H,W]` and filter
   `[K,C/groups,R,S]`. The extended and generic descriptor setters accept
   the equivalent packed strides. `miopenSetTensorDescriptorV2` accepts
   four `size_t` dimensions and optional `size_t` strides. Use null strides
   for packed defaults. Dimensions, strides and the element count must
   fit signed 32-bit indexing. When compiling against the AMD SDK, define
   `MIOPEN_BETA_API` before including the header to expose the V2 setter.
3. Call `miopenCreateConvolutionDescriptor`, then
   `miopenInitConvolutionDescriptor` with `miopenConvolution` and pairs of
   height and width values for padding, stride and dilation. Each axis has
   equal padding on both ends. Set groups after initialization using
   `miopenSetConvolutionGroupCount`. The default is one. Groups must divide
   both C and K. Setting groups to C gives depthwise convolution with
   channel multiplier K/C.
4. Get `[N,K,OH,OW]` from `miopenGetConvolutionForwardOutputDim` and
   initialize an output descriptor. Each spatial extent is
   `floor((input + 2*pad - 1 - dilation*(kernel - 1)) / stride) + 1`.
   All dimensions must be positive. Tensor element counts and padded
   spatial extents must fit signed 32-bit indices.
5. Allocate tensors on the device. Float-aligned offsets within allocations
   are supported. The destination must fit and be disjoint from both inputs.

## Convolution operations

The forward kernel uses cross-correlation with zero padding. A filter tap at
`(r,s)` reads the image at `(oy*sh - ph + r*dh, ox*sw - pw + s*dw)`.
Use these algorithm constants with the corresponding functions.

| Function | Algorithm | Inputs | Destination |
| --- | --- | --- | --- |
| `miopenConvolutionForward` | `miopenConvolutionFwdAlgoDirect` | x, w | y |
| `miopenConvolutionBackwardData` | `miopenConvolutionBwdDataAlgoDirect` | dy, w | dx |
| `miopenConvolutionBackwardWeights` | `miopenConvolutionBwdWeightsAlgoDirect` | dy, x | dw |
| `miopenConvolutionBackwardBias` | No algorithm argument | dy | db |

Each operation computes `destination = alpha * result + beta * destination`.
Pass pointers to host floats for both coefficients. Zero beta skips the old
destination read. Gradients use the corresponding forward descriptors.
Each gradient element has a single writer, including the bias reduction
over batch and spatial dimensions.

For a separate in-place bias addition, call `miopenConvolutionForwardBias`
with alpha one and beta zero. This adds `bias[oc]` to each output element.
Both bias and bias gradient use shape `[1,K,1,1]`.

All three convolution workspace queries return zero bytes for valid
descriptors. The forward query takes the filter descriptor before the
input descriptor. Pass `nullptr, 0` as the workspace arguments to each
direct call.

### Finding convolution algorithms

Aurora has one direct solver for each direction. Request at least one
result and provide storage for the returned count and performance record.
Both settings of `exhaustiveSearch` run that solver once with alpha one
and beta zero. This writes the destination, so run the search before
initializing a destination you intend to accumulate into.

| Search call | Overwrites | Field in the returned performance record |
| --- | --- | --- |
| `miopenFindConvolutionForwardAlgorithm` | y | `fwd_algo` |
| `miopenFindConvolutionBackwardDataAlgorithm` | dx | `bwd_data_algo` |
| `miopenFindConvolutionBackwardWeightsAlgorithm` | dw | `bwd_weights_algo` |

Search synchronizes the stream before and after the run and reports
elapsed wall time in milliseconds, including submission. Search outside
graph capture, then pass the returned algorithm to the corresponding
convolution call inside capture. The [bias and gradient test](../tests/conv_bias.cpp)
replays both selected backward algorithms, forward bias addition and
backward bias reduction against a CPU reference with changing inputs.

Ordinary calls enqueue work. Keep buffers alive until the stream finishes
and synchronize before consuming results on the host. Destroy the tensor
descriptors, convolution descriptor and handle when done.

Transposed convolution, other algorithms, nonpacked layouts and non-FP32
types are unsupported. See [the C++ test](../tests/miopen.cpp) for complete
forward and gradient calls with independent CPU checks. Run it with
`ctest --test-dir build -R '^miopen$' --output-on-failure`.

## Softmax and log-softmax

`miopenSoftmaxForward_V2` and `miopenSoftmaxBackward_V2` use identical packed
FP32 shapes for all operands. No convolution descriptor or workspace is
needed. Set the normalization domain with the mode argument.

| Mode | Elements normalized together |
| --- | --- |
| `MIOPEN_SOFTMAX_MODE_INSTANCE` | All C, H and W values in one batch item |
| `MIOPEN_SOFTMAX_MODE_CHANNEL` | All C values at one batch item and spatial position |

Both `MIOPEN_SOFTMAX_ACCURATE` and `MIOPEN_SOFTMAX_FAST` use the same stable
implementation. It subtracts the largest logit before exponentiating.
`MIOPEN_SOFTMAX_LOG` computes the shifted logit minus the log of the sum
of shifted exponentials. This retains finite log probabilities even when
a small probability would round to zero.

For a matrix of logits with one sample per row, use shape `[rows,classes,1,1]`.
Given a handle, descriptor and device buffers, a forward and backward pair
can be enqueued as follows.

```cpp
const float one = 1, zero = 0;
auto algorithm = MIOPEN_SOFTMAX_LOG;
auto mode = MIOPEN_SOFTMAX_MODE_CHANNEL;
auto status = miopenSoftmaxForward_V2(handle, &one, desc, x, &zero, desc, y, algorithm, mode);
if (status == miopenStatusSuccess)
    status = miopenSoftmaxBackward_V2(handle, &one, desc, y, desc, dy, &zero, desc, dx,
                                      algorithm, mode);
```

Backward expects the unscaled output of the same algorithm and mode. Each
call applies host FP32 alpha and beta to its own result. Zero beta skips the
old destination read. Exact in-place buffers are supported, including
`x == y` and `dy == dx`. Partially overlapping destinations are rejected.

Both calls support HIP stream capture. Replaying a captured graph uses the
original coefficient values and reads current data at the captured device
addresses. [The softmax test](../tests/softmax.cpp) compares repeated replays
with a double-precision CPU reference and an explicit Jacobian.

## Elementwise activations

Create a descriptor with `miopenCreateActivationDescriptor` and configure it
with `miopenSetActivationDescriptor(desc, mode, a, b, gamma)`. The descriptor
stores doubles. Kernels use FP32 copies of the parameters. The following
modes are supported.

| Mode | Forward function |
| --- | --- |
| `miopenActivationPASTHRU` | x |
| `miopenActivationLOGISTIC` | sigmoid(x) |
| `miopenActivationTANH` | b × tanh(a × x) |
| `miopenActivationRELU` | max(0, x) |
| `miopenActivationSOFTRELU` | log(1 + exp(x)) |
| `miopenActivationABS` | abs(x) |
| `miopenActivationCLIPPEDRELU` | clamp(x, 0, a) |
| `miopenActivationLEAKYRELU` | x if positive, otherwise a × x |
| `miopenActivationELU` | x if positive, otherwise a × (exp(x) − 1) |
| `miopenActivationCLAMP` | clamp(x, a, b) |

For ordinary tanh, set both a and b to one. Clipped ReLU requires a
nonnegative ceiling, and clamp requires a ≤ b. Gamma is retained for
descriptor queries. Setting `miopenActivationPOWER` returns
`miopenStatusNotImplemented`.

Use matching packed FP32 tensor descriptors. For example, given an
initialized handle, activation descriptor, tensor descriptor and device
buffers, enqueue a leaky ReLU and its gradient as follows.

```cpp
const float one = 1, zero = 0;
auto status = miopenSetActivationDescriptor(act, miopenActivationLEAKYRELU, 0.1, 0, 0);
if (status == miopenStatusSuccess)
    status = miopenActivationForward(handle, act, &one, d, x, &zero, d, y);
if (status == miopenStatusSuccess)
    status = miopenActivationBackward(handle, act, &one, d, y, d, dy, d, x, &zero, d, dx);
```

Each call computes `alpha * result + beta * old_destination` with host FP32
coefficients. Backward takes the original input and unscaled forward output.
Keep a copy of x if the forward call overwrites it and you plan to compute
gradients. Exact in-place operands are accepted. Partial overlap with a
destination is rejected.

At zero, ReLU and absolute value use slope zero, while leaky ReLU and ELU
use slope a. Clipped ReLU and clamp use slope zero at either bound.
Captured graphs retain the descriptor values from capture time. Destroy
the descriptor with `miopenDestroyActivationDescriptor` when finished.
[The activation test](../tests/activation.cpp) compares forward results
against double-precision functions and checks gradients by finite differences
away from the thresholds.

## Two-dimensional pooling

Use packed NCHW FP32 tensors. Create a descriptor with
`miopenCreatePoolingDescriptor`, then call
`miopenSet2dPoolingDescriptor(pool, mode, kh, kw, ph, pw, sh, sw)`.
Windows and strides must be positive. Each padding value must be
nonnegative and smaller than its window dimension. Padding is symmetric
on each axis and dilation is one. Query the output shape with
`miopenGetPoolingForwardOutputDim`. Batch and channel counts are unchanged.
Each spatial extent is `floor((input + 2*pad - window) / stride) + 1`.

| Mode | Forward calculation |
| --- | --- |
| `miopenPoolingMax` | Largest input in the window, ignoring padding. Ties select the first value in row-major order. |
| `miopenPoolingAverage` | Sum divided by the number of valid input elements. |
| `miopenPoolingAverageInclusive` | Sum divided by the full window area, counting padding as zero. |

For inference use `false, nullptr, 0` for the last three arguments of
`miopenPoolingForward`. For training, query
`miopenPoolingGetWorkSpaceSizeV2(pool, yDesc, &bytes)`. Both average modes
need zero bytes. Max pooling uses one unsigned 32-bit index per output
element. Allocate that workspace on the device and keep the saved indices
intact until backward finishes.

**Index compatibility.** Aurora uses `miopenIndexUint32` by default and
supports only that width. ROCm defaults to 8-bit indices. Set the type
explicitly and use the V2 size query for portable source. Aurora's legacy
`miopenPoolingGetWorkSpaceSize` returns the 32-bit max workspace size.
The default `miopenPoolingWorkspaceIndexMask` stores the winner's offset
within the window, including its padded positions. To obtain flattened
offsets within each input H × W plane, set
`miopenSetPoolingWorkSpaceIndexMode(pool, miopenPoolingWorkspaceIndexImage)`.

A max-pooling training pair can use the following sequence after creating
the descriptors and allocating input, output and gradient tensors.
Check the return values at each step in production code.

```cpp
const float one = 1, zero = 0;
miopenSetPoolingIndexType(pool, miopenIndexUint32);
size_t bytes = 0;
miopenPoolingGetWorkSpaceSizeV2(pool, yDesc, &bytes);
void* workspace = nullptr;
hipMalloc(&workspace, bytes);
miopenPoolingForward(handle, pool, &one, xDesc, x, &zero, yDesc, y, true, workspace, bytes);
miopenPoolingBackward(handle, pool, &one, yDesc, y, yDesc, dy, xDesc, x,
                      &zero, xDesc, dx, workspace);
```

Forward and backward support HIP graph capture. Allocate the workspace
before capture and keep it alive for every replay. Use disjoint inputs,
outputs and workspace. Each call applies its own host FP32 alpha and beta.
Overlapping windows accumulate all contributions to each input gradient.
Once work completes, free the workspace and destroy the descriptor with
`miopenDestroyPoolingDescriptor`. [The pooling test](../tests/pooling.cpp)
compares GPU gradients with a CPU scatter and checks both index formats
across graph replays.

## Cross-channel local response normalization

Use `miopenCreateLRNDescriptor` and `miopenSetLRNDescriptor` to configure
`miopenLRNCrossChannel`. Choose an odd positive window width W, nonnegative
normalization coefficients A and B, and positive K. These parameters must
be finite in FP32. Read the settings with `miopenGetLRNDescriptor` and
release the descriptor with `miopenDestroyLRNDescriptor`. Within-channel
normalization is unsupported.

At each batch and spatial coordinate, output channel c uses the sum of
squares of input channels within W/2 positions of c, rounded down. Missing
channels contribute zero. The normalization denominator is
`D[c] = K + (A / W) * sum_of_squares`, even at the first and last channel.
The normalized result is `x[c] * D[c]^(-B)`.

The host float scalars passed to the execution calls are separate from
A and B. Forward computes `y = alpha * normalized + beta * y`. Backward
computes `dx = alpha * Jᵀ dy + beta * dx`, where J is the Jacobian of
the normalization itself. Zero beta skips the old destination read.
Use matching packed FP32 NCHW descriptors and separate input, output
and workspace buffers.

For inference pass `false, nullptr` as the last two forward arguments.
For training allocate the byte count returned by
`miopenLRNGetWorkSpaceSize` on the device. The workspace holds one FP32
denominator per output element. A typical sequence with handle `h`,
configured LRN descriptor `norm` and tensor descriptor `d` follows.

```cpp
const float one = 1, zero = 0;
auto rc = miopenLRNForward(h, norm, &one, d, x, &zero, d, y, true, workspace);
if (rc == miopenStatusSuccess)
    rc = miopenLRNBackward(h, norm, &one, d, y, d, dy, d, x, &zero, d, dx, workspace);
```

Preserve the inputs, settings and workspace between passes. Both passes
support graph capture. Keep buffer addresses valid through the final
replay. The [LRN test](../tests/lrn.cpp) compares outputs and gradients
with a double-precision CPU reference, including windows wider than the
channel count and repeated replay with different data.

## Spatial batch normalization

Use `miopenBNSpatial` with packed FP32 input, output and gradient tensors
of shape `[N,C,H,W]`. Create a second tensor descriptor with
`miopenCreateTensorDescriptor`, then call
`miopenDeriveBNTensorDescriptor(bnDesc, xDesc, miopenBNSpatial)`. This sets
the descriptor to `[1,C,1,1]` for the scale, bias, statistics and parameter
gradient vectors. The per-activation mode is unsupported.

Each channel is normalized independently over M = N × H × W samples.
The kernel centers the data before summing and accumulates squared
deviations in a second pass. Supply a finite, positive epsilon that fits
FP32. Scale and bias are device vectors. The separate output scaling
coefficients are pointers to host floats. Keep all output spans disjoint
from one another and from inputs.

| Call | Statistics |
| --- | --- |
| `miopenBatchNormalizationForwardTraining` | Compute the batch mean and population variance. Optionally save mean and inverse standard deviation and update running estimates. |
| `miopenBatchNormalizationForwardInference` | Use the supplied mean and variance. Recompute batch statistics if either estimate is missing. |
| `miopenBatchNormalizationBackward` | Use saved mean and inverse standard deviation. Recompute both if either is missing. |

Training normalizes with `invStd = 1 / sqrt(variance + epsilon)`. Despite
its API name, `resultSaveInvVariance` holds this inverse standard deviation.
The saved pair and the running pair are independent. Omitting either
pointer in a pair disables that pair. The running update blends the old
value with the batch estimate using
`new = (1 - factor) * old + factor * estimate`. Choose a factor in [0, 1].
The running variance uses the sample variance with divisor M − 1 for
M > 1 and zero for a single sample.

For example, given a configured handle, descriptors and allocated device
buffers, these calls save the batch statistics for backward.

```cpp
float one = 1, zero = 0;
double epsilon = 1e-5;
auto status = miopenBatchNormalizationForwardTraining(
    handle, miopenBNSpatial, &one, &zero, d, x, d, y, bnDesc, scale, bias,
    0.1, runningMean, runningVariance, epsilon, savedMean, savedInvStd);
if (status == miopenStatusSuccess)
    status = miopenBatchNormalizationBackward(
        handle, miopenBNSpatial, &one, &zero, &one, &zero, d, x, d, dy, d, dx,
        bnDesc, scale, dScale, dBias, epsilon, savedMean, savedInvStd);
```

Backward accepts separate alpha and beta pairs for the input gradient
and the two parameter gradients. Each destination receives
`alpha * result + beta * old_destination`. A zero beta skips the old
destination read.

Each call enqueues one kernel and requires no workspace. The three calls
support HIP stream capture. Replays update the running statistics at the
captured device addresses. [The BatchNorm test](../tests/batchnorm.cpp)
checks graph replay, running statistics, missing pairs and gradients
against a double-precision Jacobian.

## LayerNorm and T5 RMSNorm

For compatibility with the AMD SDK, define `MIOPEN_BETA_API` before
including `<miopen/miopen.h>`. Both families use packed FP32 descriptors,
a finite positive epsilon, and distinct device buffers for each output.
Input and output data descriptors must match. The other descriptors
are checked by element count.

### LayerNorm

`miopenLayerNormForward` normalizes each contiguous suffix of an NCHW
tensor. As in the [MIOpen driver](https://github.com/ROCm/MIOpen/blob/develop/driver/layernorm_driver.hpp),
`normalized_dim` is the zero-based axis where that suffix starts.

| Axis | Normalized dimensions | Elements per weight or bias | Elements per saved statistic |
| --- | --- | --- | --- |
| 3 | W | W | N × C × H |
| 2 | HW | H × W | N × C |
| 1 | CHW | C × H × W | N |
| 0 | NCHW | N × C × H × W | 1 |

The operation saves each row's mean and reciprocal standard deviation
`rstd = 1 / sqrt(population_variance + epsilon)`. In `MIOPEN_WEIGHT_BIAS`
mode it computes `y = (x - mean) * rstd * weight + bias`. In
`MIOPEN_ELEMENTWISE_AFFINE` mode it uses unit weights and zero bias.
Both modes require parameter buffers and produce gradients for the
input, weight and bias. The fused-add modes are unsupported.

For example, use a descriptor `d` for NCHW, `p` for 1 × C × H × W and
`s` for N × 1 × 1 × 1 to normalize each sample independently.

```cpp
constexpr auto mode = MIOPEN_WEIGHT_BIAS;
constexpr int axis = 1;
auto rc = miopenLayerNormForward(handle, mode, d, x, p, weight, p, bias,
                                 1e-5f, axis, d, y, s, mean, s, rstd);
if (rc == miopenStatusSuccess)
    rc = miopenLayerNormBackward(handle, mode, nullptr, 0, d, dy, d, x, p, weight,
                                 s, mean, s, rstd, axis, d, dx, p, dw, p, db);
```

### T5 RMSNorm

`miopenT5LayerNormForward` uses the last dimension, matching the
[MIOpen T5 driver](https://github.com/ROCm/MIOpen/blob/develop/driver/t5layernorm_driver.hpp).
For each of N × C × H rows it saves `rstd = 1 / sqrt(mean(x²) + epsilon)`.
The output is `x * rstd * weight` with `MIOPEN_WEIGHT_BIAS_T5`, or
`x * rstd` with `MIOPEN_ELEMENTWISE_AFFINE_T5`. Neither mode takes
a bias. Supply W weights and N × C × H saved reciprocals.
`miopenT5LayerNormBackward` writes input and weight gradients.

Both `miopenGetLayerNormBackwardWorkspaceSize` and
`miopenGetT5LayerNormBackwardWorkspaceSize` return zero bytes on Aurora.
Forward and backward enqueue on the handle stream and support graph
capture. Keep all buffers alive through the last replay. The
[normalization test](../tests/layernorm.cpp) replays both passes with
changing inputs and compares gradients against a double-precision
Jacobian, including singleton widths and constant rows.

### Aurora activation extensions

Aurora's activation descriptors also accept `auroraActivationSiLU`,
`auroraActivationGELU` and `auroraActivationGELUTanh`. Guard these with
`AURORA_MIOPEN_GATED_ACTIVATIONS` in programs built against multiple SDKs.
They are local extensions. SiLU uses x times the logistic function.
The standard GELU variant evaluates a normal CDF approximation and its
backward kernel uses the CDF plus x times the normal density. The tanh
variant uses the cubic approximation in both passes. The activation test
checks all three against double-precision functions and finite differences.
