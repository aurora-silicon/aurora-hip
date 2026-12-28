# MIOpen convolution

Include `<miopen/miopen.h>` and link the installed CMake target
`AuroraHIP::miopen` or pass `-lMIOpen` or `-lmiopen` to Aurora's `hipcc`.
The implementation runs direct FP32 convolution and its gradients on the HIP
stream associated with a MIOpen handle.

## Tensor layout and setup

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

## Operations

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
