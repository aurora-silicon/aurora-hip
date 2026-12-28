#pragma once
#include <hip/hip_runtime.h>

extern "C" hipError_t hipExtModuleLaunchKernel(hipFunction_t fn, uint32_t gx, uint32_t gy, uint32_t gz,
                                     uint32_t bx, uint32_t by, uint32_t bz, size_t shared,
                                     hipStream_t stream, void** args, void** extra,
                                     hipEvent_t start = nullptr, hipEvent_t stop = nullptr,
                                     uint32_t flags = 0);

extern "C" hipError_t hipHccModuleLaunchKernel(hipFunction_t fn, uint32_t gx, uint32_t gy, uint32_t gz,
                                     uint32_t bx, uint32_t by, uint32_t bz, size_t shared,
                                     hipStream_t stream, void** args, void** extra,
                                     hipEvent_t start = nullptr, hipEvent_t stop = nullptr);

template<class... Formal, class... Actual>
void hipExtLaunchKernelGGL(hipError_t (*fn)(dim3, dim3, size_t, hipStream_t, Formal...),
                           dim3 grid, dim3 block, uint32_t shared, hipStream_t stream,
                           hipEvent_t start, hipEvent_t stop, uint32_t flags, Actual&&... values) {
    [&](Formal... args) {
        void* slots[] = {&args...};
        hipExtLaunchKernel(reinterpret_cast<const void*>(fn), grid, block, slots,
                           shared, stream, start, stop, int(flags));
    }(std::forward<Actual>(values)...);
}
