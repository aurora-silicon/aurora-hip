#pragma once
#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIP_PLATFORM_NVIDIA__)
#define __HIP_PLATFORM_AMD__ 1
#endif

// hip_runtime.h also supplies the HIP version macros.
#include <hip/hip_runtime.h>

#define hipCooperativeLaunchMultiDeviceNoPreSync 0x01u
#define hipCooperativeLaunchMultiDeviceNoPostSync 0x02u

typedef struct hipLaunchParams_t {
    void* func;
    dim3 gridDim;
    dim3 blockDim;
    void** args;
    size_t sharedMem;
    hipStream_t stream;
} hipLaunchParams;

// The runtime owns one Vulkan device. Preserve its normal cooperative launch
// validation for one grid and refuse requests that require multiple devices.
extern "C" inline hipError_t
hipLaunchCooperativeKernelMultiDevice(hipLaunchParams* launches, int devices, unsigned flags = 0) {
    constexpr unsigned supported =
        hipCooperativeLaunchMultiDeviceNoPreSync | hipCooperativeLaunchMultiDeviceNoPostSync;
    if (!launches || devices <= 0 || (flags & ~supported))
        return aurora::recordError(hipErrorInvalidValue);
    if (devices != 1)
        return aurora::recordError(hipErrorNotSupported);
    const auto& p = launches[0];
    if (p.sharedMem > UINT32_MAX)
        return aurora::recordError(hipErrorInvalidConfiguration);
    return hipLaunchCooperativeKernel(p.func, p.gridDim, p.blockDim, p.args,
                                      static_cast<unsigned>(p.sharedMem), p.stream);
}
