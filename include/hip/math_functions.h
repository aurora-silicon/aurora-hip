#pragma once

#include <hip/hip_vector_types.h>
#include <cmath>
#include <cstdint>
#include <limits>

// Host versions of AMD's packed integer dot products. Kernels use ROCm's
// device definitions, which the compiler lowers to the packed instructions.
namespace aurora {
template <class T> constexpr T mixedDot(int64_t sum, T accumulator, bool saturate) {
    sum += accumulator;
    if (saturate) {
        constexpr int64_t low = std::numeric_limits<T>::min(), high = std::numeric_limits<T>::max();
        sum = sum < low ? low : sum > high ? high : sum;
    }
    return static_cast<T>(sum);
}
// A scalar operand packs eight four-bit lanes.
template <class T> constexpr int64_t nibbleDot(T a, T b) {
    int64_t sum = 0;
    for (int i = 28; i >= 0; i -= 4)
        sum += static_cast<int64_t>(static_cast<T>(static_cast<uint32_t>(a) << i) >> 28) *
               (static_cast<T>(static_cast<uint32_t>(b) << i) >> 28);
    return sum;
}
} // namespace aurora

inline int amd_mixed_dot(short2 a, short2 b, int c, bool saturate) {
    return aurora::mixedDot(int64_t{a.x} * b.x + int64_t{a.y} * b.y, c, saturate);
}
inline unsigned amd_mixed_dot(ushort2 a, ushort2 b, unsigned c, bool saturate) {
    return aurora::mixedDot(int64_t{a.x} * b.x + int64_t{a.y} * b.y, c, saturate);
}
inline int amd_mixed_dot(char4 a, char4 b, int c, bool saturate) {
    return aurora::mixedDot(int64_t{a.x} * b.x + a.y * b.y + a.z * b.z + a.w * b.w, c, saturate);
}
inline unsigned amd_mixed_dot(uchar4 a, uchar4 b, unsigned c, bool saturate) {
    return aurora::mixedDot(int64_t{a.x} * b.x + a.y * b.y + a.z * b.z + a.w * b.w, c, saturate);
}
inline int amd_mixed_dot(int a, int b, int c, bool saturate) {
    return aurora::mixedDot(aurora::nibbleDot(a, b), c, saturate);
}
inline unsigned amd_mixed_dot(unsigned a, unsigned b, unsigned c, bool saturate) {
    return aurora::mixedDot(aurora::nibbleDot(a, b), c, saturate);
}
