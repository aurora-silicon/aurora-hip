// rocFFT orders dimensions fastest first. A shifted impulse reveals both
// axis order and batch separation without relying on inverse cancellation.
#include "device_buffer.hpp"
#include <rocfft/rocfft.h>
#include <hip/hip_complex.h>
#include <algorithm>
#include <cmath>
#include <complex>

void check_volume(size_t rank, bool real, bool inplace, hipStream_t stream) {
    constexpr int batch = 3;
    const size_t dims[] = {16, 8, 4};
    const int w = dims[0], h = rank >= 2 ? dims[1] : 1, d = rank == 3 ? dims[2] : 1;
    const int bins = real ? w / 2 + 1 : w;
    const int pitch = real ? (inplace ? 2 * bins : w) : 2 * w;
    const int volume = d * h * w, stored = d * h * pitch;
    std::vector<float> input(batch * stored), restored(input.size());
    for (int b = 0; b < batch; ++b) {
        int offset = b * stored + (((b + 1) % d) * h + (2 * b + 1) % h) * pitch;
        input[offset + (real ? 1 : 2) * (3 * b + 1)] = float(b + 1);
    }
    Buffer<float> signal(input);
    Buffer<hipComplex> spectrum(inplace ? 0 : batch * d * h * bins);
    void* src[] = {signal.ptr};
    void* freq[] = {inplace ? src[0] : static_cast<void*>(spectrum.ptr)};
    rocfft_plan forward{}, inverse{};
    const auto placement = inplace ? rocfft_placement_inplace : rocfft_placement_notinplace;
    CHECK(rocfft_plan_create(&forward, placement, real ? rocfft_transform_type_real_forward
        : rocfft_transform_type_complex_forward, rocfft_precision_single, rank, dims, batch, nullptr));
    CHECK(rocfft_plan_create(&inverse, placement, real ? rocfft_transform_type_real_inverse
        : rocfft_transform_type_complex_inverse, rocfft_precision_single, rank, dims, batch, nullptr));
    rocfft_execution_info info{};
    CHECK(rocfft_execution_info_create(&info));
    CHECK(rocfft_execution_info_set_stream(info, stream));
    size_t first = 0, second = 0;
    CHECK(rocfft_plan_get_work_buffer_size(forward, &first));
    CHECK(rocfft_plan_get_work_buffer_size(inverse, &second));
    const auto bytes = std::max(first, second);
    Buffer<unsigned char> work(bytes);
    if (bytes) CHECK(rocfft_execution_info_set_work_buffer(info, work.ptr, bytes));
    CHECK(rocfft_execute(forward, src, inplace ? nullptr : freq, info));
    CHECK(hipStreamSynchronize(stream));
    std::vector<hipComplex> actual(batch * d * h * bins);
    CHECK(hipMemcpy(actual.data(), freq[0], actual.size() * sizeof(hipComplex), hipMemcpyDeviceToHost));
    for (int b = 0; b < batch; ++b)
        for (int z = 0; z < d; ++z)
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < bins; ++x) {
                    double phase = -6.283185307179586 * (double(z * ((b + 1) % d)) / d
                        + double(y * ((2 * b + 1) % h)) / h + double(x * (3 * b + 1)) / w);
                    auto val = actual[((b * d + z) * h + y) * bins + x];
                    auto diff = std::complex<double>(val.x, val.y) - std::polar(double(b + 1), phase);
                    if (!(std::abs(diff) < 1e-5)) std::exit(1);
                }
    CHECK(rocfft_execute(inverse, freq, inplace ? nullptr : src, info));
    CHECK(hipStreamSynchronize(stream));
    CHECK(hipMemcpy(restored.data(), signal.ptr, restored.size() * sizeof(float), hipMemcpyDeviceToHost));
    for (int i = 0; i < batch * stored; ++i)
        if ((!real || i % pitch < w) && !(std::abs(restored[i] / volume - input[i]) < 5e-6))
            std::exit(1);
    CHECK(rocfft_execution_info_destroy(info));
    CHECK(rocfft_plan_destroy(forward));
    CHECK(rocfft_plan_destroy(inverse));
}

int main() {
    CHECK(rocfft_setup());
    hipStream_t stream{};
    CHECK(hipStreamCreate(&stream));
    for (size_t rank : {1, 2, 3})
        for (bool real : {true, false})
            for (bool inplace : {true, false})
                check_volume(rank, real, inplace, stream);
    CHECK(hipStreamDestroy(stream));
    CHECK(rocfft_cleanup());
    std::puts("rocFFT matched all shifted impulse bins across 12 batched plan pairs");
}
