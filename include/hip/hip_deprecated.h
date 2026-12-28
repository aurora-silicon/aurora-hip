// SPDX-License-Identifier: MIT
#pragma once

#include <hip/hip_runtime.h>

// ROCm keeps the first revision of hipDeviceProp_t under this name for
// callers built against its original layout. Aurora has only ever had one
// layout, so the revision is the current structure.
typedef hipDeviceProp_t hipDeviceProp_tR0000;

inline hipError_t hipGetDevicePropertiesR0000(hipDeviceProp_tR0000* prop, int device) {
    return hipGetDeviceProperties(prop, device);
}
inline hipError_t hipChooseDeviceR0000(int* device, const hipDeviceProp_tR0000* prop) {
    return hipChooseDevice(device, prop);
}
