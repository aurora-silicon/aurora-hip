# MIOpen convolution and softmax

Include `<miopen/miopen.h>` and link the installed CMake target
`AuroraHIP::miopen` or pass `-lMIOpen` or `-lmiopen` to Aurora's `hipcc`.
FP32 convolution, softmax and their gradients run on the HIP stream
associated with the MIOpen handle.

## Convolution setup

1. Create a handle with `miopenCreate` or `miopenCreateWithStream`. Change
   streams with `miopenSetStream`. The caller owns the stream.
2. Use `miopenCreateTensorDescriptor` and `miopenSet4dTensorDescriptor` to
   describe packed `miopenFloat` input `[N,C,H,W]` and filter
   `[K,C/groups,R,S]`. The extended and generic descriptor setters accept
   the equivalent packed strides.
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
direct call. The optional `miopenFindConvolutionForwardAlgorithm` runs
the direct kernel once with alpha one and beta zero, overwriting y. It
synchronizes the stream before and after that run and reports elapsed wall
time in milliseconds, including submission.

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
