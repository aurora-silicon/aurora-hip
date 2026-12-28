#pragma once
#include <hip/hip_runtime.h>

// One definition in the companion TU, plus inline and internal definitions
// that must survive inclusion in both TUs without duplicate registrations.
__global__ void external_empty();
__global__ void header_empty() {}
static __global__ void local_empty() {}
const void* other_header_address();
const void* other_local_address();
