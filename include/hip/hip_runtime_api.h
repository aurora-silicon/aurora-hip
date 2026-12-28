#pragma once
#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIP_PLATFORM_NVIDIA__)
#define __HIP_PLATFORM_AMD__ 1
#endif

// hip_runtime.h also supplies the HIP version macros.
#include <hip/hip_runtime.h>
