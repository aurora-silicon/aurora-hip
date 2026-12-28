// Fuse interleaved 3-axis displacements, then reset the running position
// at each track boundary. Long tracks cross multiple workgroup boundaries.
#include "device_buffer.hpp"
#include <hipblas/hipblas.h>
#include <rocprim/device/device_scan_by_key.hpp>
#include <algorithm>
#include <cmath>

int main() {
    constexpr int frames = 16387, axes = 3, count = frames * axes;
    std::vector<float> a(count), b(count), expected(count), result(count);
    std::vector<unsigned> keys(count);
    int tracks = 0;
    for (int first = 0; first < frames; ++tracks) {
        int last = std::min(frames, first + 1 + (tracks * 131 % 1023));
        for (int axis = 0; axis < axes; ++axis) {
            float position = 0;
            for (int i = first; i < last; ++i) {
                int in = i * axes + axis, out = axis * frames + i;
                a[in] = float(in % 53 - 26) / 16;
                b[in] = float(in * 7 % 39 - 19) / 32;
                keys[out] = 3 * tracks + axis;
                position += .75f * a[in] + .25f * b[in];
                expected[out] = position;
            }
        }
        first = last;
    }

    Buffer<float> left(a), right(b), fused(count), paths(count);
    Buffer<unsigned> labels(keys);
    hipblasHandle_t handle{};
    CHECK(hipblasCreate(&handle));
    const float alpha = .75f, beta = .25f;
    CHECK(hipblasSgeam(handle, HIPBLAS_OP_T, HIPBLAS_OP_T, frames, axes,
                       &alpha, left.ptr, axes, &beta, right.ptr, axes, fused.ptr, frames));
    size_t bytes = 0;
    auto scan = [&](void* temp) {
        return rocprim::inclusive_scan_by_key(temp, bytes, labels.ptr, fused.ptr, paths.ptr, count);
    };
    CHECK(scan(nullptr));
    Buffer<unsigned char> scratch(std::max<size_t>(bytes, 1));
    CHECK(scan(scratch.ptr));
    CHECK(hipMemcpy(result.data(), paths.ptr, count * sizeof(float), hipMemcpyDeviceToHost));
    CHECK(hipblasDestroy(handle));
    for (int i = 0; i < count; ++i) {
        if (result[i] != expected[i]) {
            std::fprintf(stderr, "coordinate %d got %g expected %g\n", i, result[i], expected[i]);
            return 1;
        }
    }
    std::printf("Trajectories matched all %d coordinates across %d tracks\n", count, tracks);
}
