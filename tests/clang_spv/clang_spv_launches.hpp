#pragma once
#include <hip/hip_runtime.h>

namespace first {
template <class T> __global__ void set(T* out, T x) { *out = x; }
} // namespace first

namespace second {
template <class T> __global__ void set(T* out, T x) { *out = x + 1; }
} // namespace second

template <class T> bool check_launch(T* ptr) {
    first::set<T><<<dim3(1), static_cast<unsigned>(1)>>>(ptr, T(41));
    if (hipGetLastError() || hipDeviceSynchronize() || *ptr != T(41))
        return false;
    hipLaunchKernelGGL(HIP_KERNEL_NAME(second::set<T>), 1, 1, 0, nullptr, ptr, T(41));
    return !hipGetLastError() && !hipDeviceSynchronize() && *ptr == T(42);
}
