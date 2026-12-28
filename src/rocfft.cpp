#include <rocfft/rocfft.h>
#include <hipfft/hipfft.h>

#include <cstdint>
#include <new>

// Keep the public plan immutable. The selected stream belongs to a single
// execution, so simultaneous calls never mutate a shared hipFFT handle.
struct rocfft_plan_t {
    hipfftHandle handle;
    int direction;
    bool inplace;
};

hipfftResult auroraFftExecute(hipfftHandle plan, hipStream_t stream, void* input, void* output,
                              int direction);

struct rocfft_execution_info_t {
    hipStream_t stream{};
};

namespace {
rocfft_status status(hipfftResult result) {
    switch (result) {
    case HIPFFT_SUCCESS: return rocfft_status_success;
    case HIPFFT_INVALID_SIZE: return rocfft_status_invalid_dimensions;
    case HIPFFT_INVALID_PLAN:
    case HIPFFT_INVALID_TYPE:
    case HIPFFT_INVALID_VALUE:
    case HIPFFT_NOT_SUPPORTED: return rocfft_status_invalid_arg_value;
    default: return rocfft_status_failure;
    }
}
} // namespace

// No process-global plan cache or workspace needs initialization.
rocfft_status rocfft_setup() { return rocfft_status_success; }
rocfft_status rocfft_cleanup() { return rocfft_status_success; }

rocfft_status rocfft_plan_create(rocfft_plan* out, rocfft_result_placement placement,
    rocfft_transform_type transform, rocfft_precision precision, size_t rank,
    const size_t* lengths, size_t batch, rocfft_plan_description description) {
    if (!out) return rocfft_status_invalid_arg_value;
    *out = nullptr;
    if (!lengths || description || precision != rocfft_precision_single ||
        (placement != rocfft_placement_inplace && placement != rocfft_placement_notinplace))
        return rocfft_status_invalid_arg_value;
    if (rank < 1 || rank > 3 || !batch || batch > INT32_MAX)
        return rocfft_status_invalid_dimensions;

    rocfft_plan_t plan{};
    plan.inplace = placement == rocfft_placement_inplace;
    int dims[3];
    hipfftType type;
    switch (transform) {
    case rocfft_transform_type_complex_forward:
    case rocfft_transform_type_complex_inverse:
        type = HIPFFT_C2C;
        plan.direction = transform == rocfft_transform_type_complex_forward
                             ? HIPFFT_FORWARD : HIPFFT_BACKWARD;
        break;
    case rocfft_transform_type_real_forward: type = HIPFFT_R2C; break;
    case rocfft_transform_type_real_inverse: type = HIPFFT_C2R; break;
    default: return rocfft_status_invalid_arg_value;
    }
    // rocFFT lists the contiguous dimension first. Reject oversized
    // products before multiplication and before narrowing to the HIP ABI.
    size_t total = batch;
    for (size_t i = 0; i < rank; ++i) {
        size_t length = lengths[i];
        if (!length || length > INT32_MAX / total)
            return rocfft_status_invalid_dimensions;
        total *= length;
        dims[rank - i - 1] = int(length);
    }
    auto result = hipfftPlanMany(&plan.handle, int(rank), dims, nullptr, 1, 0,
                                 nullptr, 1, 0, type, int(batch));
    if (result != HIPFFT_SUCCESS) return status(result);
    *out = new (std::nothrow) rocfft_plan_t(plan);
    if (!*out) hipfftDestroy(plan.handle);
    return *out ? rocfft_status_success : rocfft_status_failure;
}

rocfft_status rocfft_plan_destroy(rocfft_plan plan) {
    if (!plan) return rocfft_status_invalid_arg_value;
    auto result = hipfftDestroy(plan->handle);
    delete plan;
    return status(result);
}
rocfft_status rocfft_plan_get_work_buffer_size(rocfft_plan plan, size_t* bytes) {
    if (!plan || !bytes) return rocfft_status_invalid_arg_value;
    *bytes = 0;
    return rocfft_status_success;
}

rocfft_status rocfft_execution_info_create(rocfft_execution_info* info) {
    if (!info) return rocfft_status_invalid_arg_value;
    *info = new (std::nothrow) rocfft_execution_info_t;
    return *info ? rocfft_status_success : rocfft_status_failure;
}
rocfft_status rocfft_execution_info_destroy(rocfft_execution_info info) {
    if (!info) return rocfft_status_invalid_arg_value;
    delete info;
    return rocfft_status_success;
}
rocfft_status rocfft_execution_info_set_stream(rocfft_execution_info info, void* stream) {
    if (!info) return rocfft_status_invalid_arg_value;
    info->stream = static_cast<hipStream_t>(stream);
    return rocfft_status_success;
}
rocfft_status rocfft_execution_info_set_work_buffer(rocfft_execution_info info,
                                                     void* work, size_t bytes) {
    if (!info) return rocfft_status_invalid_arg_value;
    // The plan owns any required workspace. No user buffer is retained.
    if (!work && bytes) return rocfft_status_invalid_work_buffer;
    return rocfft_status_success;
}

rocfft_status rocfft_execute(rocfft_plan plan, void* input[], void* output[],
                             rocfft_execution_info info) {
    if (!plan || !input || !input[0]) return rocfft_status_invalid_arg_value;
    void* src = input[0];
    if (!plan->inplace && (!output || !output[0] || src == output[0]))
        return rocfft_status_invalid_arg_value;
    void* dst = plan->inplace ? src : output[0];

    return status(auroraFftExecute(plan->handle, info ? info->stream : nullptr,
                                   src, dst, plan->direction));
}
