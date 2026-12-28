// Estimate a circular translation by maximizing the correlation of two 3D volumes.
#include "device_buffer.hpp"
#include <hipblas/hipblas.h>
#include <hipfft/hipfft.h>
#include <algorithm>
#include <cmath>
#include <random>

__global__ void cross_spectrum(const float2* a, const float2* b, float2* out, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float2 x = a[i];
        float2 y = b[i];
        out[i] = make_float2(x.x * y.x + x.y * y.y, x.x * y.y - x.y * y.x);
    }
}

int main() {
    constexpr int d = 8, h = 16, w = 32, n = d * h * w;
    constexpr int bins = d * h * (w / 2 + 1);
    constexpr int dz = 3, dy = -5, dx = 7;
    auto shifted = [](int i, int z, int y, int x) {
        return (((i / (h*w) + z + d) % d * h + (i / w + y + h) % h) * w + (i + x + w) % w);
    };
    std::mt19937 random(317);
    std::vector<float> a(n), b(n), corr(n);
    for (int i = 0; i < n; ++i) {
        a[i] = (int(random() % 129) - 64) / 64.f;
        b[shifted(i, dz, dy, dx)] = a[i];
    }
    Buffer<float> left(a), right(b), result(n);
    Buffer<hipComplex> fa(bins), fb(bins), product(bins);
    hipfftHandle forward{}, inverse{};
    hipblasHandle_t blas{};
    CHECK(hipblasCreate(&blas));
    CHECK(hipfftPlan3d(&forward, d, h, w, HIPFFT_R2C));
    CHECK(hipfftPlan3d(&inverse, d, h, w, HIPFFT_C2R));
    CHECK(hipfftExecR2C(forward, left.ptr, fa.ptr));
    CHECK(hipfftExecR2C(forward, right.ptr, fb.ptr));
    cross_spectrum<<<(bins + 127) / 128, 128>>>(reinterpret_cast<float2*>(fa.ptr),
        reinterpret_cast<float2*>(fb.ptr), reinterpret_cast<float2*>(product.ptr), bins);
    CHECK(hipGetLastError());
    // Normalize both the unnormalized inverse and the number of samples.
    const hipComplex scale = make_hipComplex(1.f / n / n, 0);
    CHECK(hipblasCscal(blas, bins, &scale, product.ptr, 1));
    CHECK(hipfftExecC2R(inverse, product.ptr, result.ptr));
    CHECK(hipMemcpy(corr.data(), result.ptr, n * sizeof(float), hipMemcpyDeviceToHost));
    CHECK(hipfftDestroy(forward));
    CHECK(hipfftDestroy(inverse));
    CHECK(hipblasDestroy(blas));

    double worst = 0;
    for (int j = 0; j < n; ++j) {
        double sum = 0;
        for (int i = 0; i < n; ++i)
            sum += double(a[i]) * b[shifted(i, j / (h*w), j / w % h, j % w)];
        if (!std::isfinite(corr[j])) return 1;
        worst = std::max(worst, std::abs(corr[j] - sum / n));
    }
    auto peak = std::max_element(corr.begin(), corr.end()) - corr.begin();
    std::printf("Volume registration peak (%td,%td,%td), max correlation error %.3g\n",
                peak / (h*w), peak / w % h, peak % w, worst);
    return peak != shifted(0, dz, dy, dx) || worst > 2.e-6;
}
