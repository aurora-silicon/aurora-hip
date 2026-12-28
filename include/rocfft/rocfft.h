#pragma once

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct rocfft_plan_t* rocfft_plan;
typedef struct rocfft_plan_description_t* rocfft_plan_description;
typedef struct rocfft_execution_info_t* rocfft_execution_info;

typedef enum rocfft_status_e {
    rocfft_status_success = 0,
    rocfft_status_failure,
    rocfft_status_invalid_arg_value,
    rocfft_status_invalid_dimensions,
    rocfft_status_invalid_array_type,
    rocfft_status_invalid_strides,
    rocfft_status_invalid_distance,
    rocfft_status_invalid_offset,
    rocfft_status_invalid_work_buffer
} rocfft_status;

typedef enum rocfft_transform_type_e {
    rocfft_transform_type_complex_forward = 0,
    rocfft_transform_type_complex_inverse,
    rocfft_transform_type_real_forward,
    rocfft_transform_type_real_inverse
} rocfft_transform_type;

typedef enum rocfft_precision_e {
    rocfft_precision_single = 0,
    rocfft_precision_double,
    rocfft_precision_half
} rocfft_precision;

typedef enum rocfft_result_placement_e {
    rocfft_placement_inplace = 0,
    rocfft_placement_notinplace
} rocfft_result_placement;

rocfft_status rocfft_setup(void);
rocfft_status rocfft_cleanup(void);
rocfft_status rocfft_plan_create(rocfft_plan* plan, rocfft_result_placement placement,
    rocfft_transform_type transform_type, rocfft_precision precision, size_t dimensions,
    const size_t* lengths, size_t number_of_transforms, const rocfft_plan_description description);
rocfft_status rocfft_plan_destroy(rocfft_plan plan);
rocfft_status rocfft_plan_get_work_buffer_size(const rocfft_plan plan, size_t* size_in_bytes);
rocfft_status rocfft_execution_info_create(rocfft_execution_info* info);
rocfft_status rocfft_execution_info_destroy(rocfft_execution_info info);
rocfft_status rocfft_execution_info_set_stream(rocfft_execution_info info, void* stream);
rocfft_status rocfft_execution_info_set_work_buffer(rocfft_execution_info info,
    void* work_buffer, size_t size_in_bytes);
rocfft_status rocfft_execute(const rocfft_plan plan, void* in_buffer[], void* out_buffer[],
                             rocfft_execution_info info);

#ifdef __cplusplus
}
#endif
