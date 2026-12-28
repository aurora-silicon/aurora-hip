# rocFFT source API

Include `<rocfft/rocfft.h>` for the C interface to Aurora's
[hipFFT implementation](fft.md). Link the installed CMake target
`AuroraHIP::fft` or pass `-lrocfft` to Aurora's `hipcc`. Both select the
same library as hipFFT. The adapter supports the four FP32
transform types for one, two and three dimensions. Each length must be
a positive power of two. Pass a null plan description for the default
interleaved layouts. The product of lengths times the batch count must
fit 2,147,483,647 elements. The device's storage-buffer limit may be lower.

## Layout and placement

**rocFFT takes lengths in fastest-axis-first order.** A row-major volume
with shape [depth, height, width] uses `{width, height, depth}`. Specify the
original real dimensions for both directions of a real transform.
Batches follow each other contiguously.

| Transform type | Input | Output |
| --- | --- | --- |
| `rocfft_transform_type_complex_forward` | Complex | Complex, negative exponent |
| `rocfft_transform_type_complex_inverse` | Complex | Complex, positive exponent |
| `rocfft_transform_type_real_forward` | Real | Hermitian spectrum |
| `rocfft_transform_type_real_inverse` | Hermitian spectrum | Real |

A complex value uses two floats in real, imaginary order. For a real
transform the stored spectrum has `width / 2 + 1` complex entries per
row. The remaining axes retain their lengths. A forward and inverse pair
scales a signal by the product of its dimensions, independently per batch.

- With `rocfft_placement_notinplace`, pass disjoint input and output
  buffers. Real rows contain exactly width floats.
- With `rocfft_placement_inplace`, pass one buffer in the input pointer
  array. The output array is ignored and may be null. For real transforms
  provide `2 * (width / 2 + 1)` floats per row and align the base for
  complex elements.

## Executing a plan

Call `rocfft_setup()` before creating plans and `rocfft_cleanup()` after
destroying them. The following example enqueues two real 4 × 8 × 16
volumes on an existing HIP stream. The input allocation holds 1,024
floats and the output holds 576 complex values. Both buffers must stay
alive through completion.

```cpp
#include <hip/hip_runtime.h>
#include <rocfft/rocfft.h>

rocfft_status transform(void* samples, void* bins, hipStream_t stream) {
    const size_t lengths[] = {16, 8, 4};
    rocfft_plan plan = nullptr;
    auto status = rocfft_plan_create(&plan, rocfft_placement_notinplace,
        rocfft_transform_type_real_forward, rocfft_precision_single, 3, lengths, 2, nullptr);
    if (status != rocfft_status_success) return status;
    rocfft_execution_info info = nullptr;
    status = rocfft_execution_info_create(&info);
    if (status == rocfft_status_success)
        status = rocfft_execution_info_set_stream(info, stream);
    void* input[] = {samples};
    void* output[] = {bins};
    if (status == rocfft_status_success)
        status = rocfft_execute(plan, input, output, info);
    if (info) rocfft_execution_info_destroy(info);
    rocfft_plan_destroy(plan);
    return status;
}
```

Pass the stream handle directly to `rocfft_execution_info_set_stream`.
A null execution info handle selects the default stream. One immutable
plan can serve concurrent calls with separate execution info handles
and independent buffers. Each call makes a private hipFFT host plan and
copies the launch arguments before returning. The same operations support
HIP stream capture. Retain the captured device buffers until the final
graph execution completes.

`rocfft_plan_get_work_buffer_size` reports zero bytes for all supported
plans. A work buffer supplied through `rocfft_execution_info_set_work_buffer`
is unused. Nonzero size with a null pointer returns
`rocfft_status_invalid_work_buffer`.

Half and double precision, custom plan descriptions, planar arrays,
user-defined strides, callbacks and distributed transforms are outside
this subset.

The [volume example](../examples/rocfft_volume.cpp) checks all three ranks
with both placements and real and complex input. Each batch places its
impulse at a different coordinate. The example compares every computed
bin with the expected phase before checking the inverse transform.
