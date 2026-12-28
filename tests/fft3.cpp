// Direct, nonseparable CPU sums cover all three axes, independent volumes
// and the Hermitian symmetry of the compressed last dimension.
#include <hip/hip_runtime.h>
#include <hipfft/hipfft.h>
#if __has_include(<cufft.h>) && !defined(__HIP_PLATFORM_AMD__)
#include <cufft.h>
#define CHECK_CUFFT_ALIAS 1
#endif

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr); std::exit(1); \
} } while (false)
#define FFT(call) CHECK((call) == HIPFFT_SUCCESS)
#define HIP(call) CHECK((call) == hipSuccess)

namespace {
using Complex = std::complex<double>;
constexpr double tau = 6.283185307179586;
constexpr float guard = -1321.5f;

struct Shape {
    int d, h, w, batch;
    int size() const { return d * h * w; }
    int bins() const { return d * h * (w / 2 + 1); }

    hipfftHandle plan(hipfftType type, hipStream_t stream) const {
        hipfftHandle p{};
        if (batch == 1) {
#if defined(CHECK_CUFFT_ALIAS)
            if (type == HIPFFT_C2R)
                CHECK(cufftPlan3d(&p, d, h, w, CUFFT_C2R) == CUFFT_SUCCESS);
            else
#endif
                FFT(hipfftPlan3d(&p, d, h, w, type));
        } else {
            int dims[] = {d, h, w};
            FFT(hipfftPlanMany(&p, 3, dims, nullptr, 1, type == HIPFFT_C2R ? bins() : size(),
                               nullptr, 1, type == HIPFFT_R2C ? bins() : size(), type, batch));
        }
        FFT(hipfftSetStream(p, stream));
        return p;
    }
};

struct Buffer {
    float* base{};
    int count;
    explicit Buffer(int floats) : count(floats) {
        HIP(hipMallocManaged(&base, (count + 4) * sizeof(float)));
        std::fill_n(base, count + 4, guard);
    }
    float* data() { return base + 2; }
    hipfftComplex* complex() { return reinterpret_cast<hipfftComplex*>(data()); }
    void bounds() const {
        CHECK(base[0] == guard && base[1] == guard);
        CHECK(base[count + 2] == guard && base[count + 3] == guard);
    }
    ~Buffer() { HIP(hipFree(base)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

Complex dft(Shape s, const Complex* x, int u, int v, int k, int sign) {
    Complex sum{};
    for (int z = 0; z < s.d; ++z)
        for (int y = 0; y < s.h; ++y)
            for (int i = 0; i < s.w; ++i) {
                double phase = double(z * u) / s.d + double(y * v) / s.h + double(i * k) / s.w;
                sum += x[(z * s.h + y) * s.w + i] * std::polar(1., sign * tau * phase);
            }
    return sum;
}

void near(Complex actual, Complex reference, double tolerance) {
    if (!(std::abs(actual - reference) <= tolerance)) {
        std::fprintf(stderr, "expected (%g,%g), got (%g,%g)\n", reference.real(), reference.imag(),
                     actual.real(), actual.imag());
        std::exit(1);
    }
}

void run(hipStream_t stream, Shape s, bool real, bool inplace) {
    const int bins = real ? s.w / 2 + 1 : s.w;
    const int pitch = real && !inplace ? s.w : 2 * bins;
    const int words = s.batch * s.d * s.h * pitch;
    const int stored = s.batch * s.d * s.h * bins;
    Buffer input(words), spectrum(2 * stored), result(words);
    auto f = s.plan(real ? HIPFFT_R2C : HIPFFT_C2C, stream);
    auto b = s.plan(real ? HIPFFT_C2R : HIPFFT_C2C, stream);
    auto freq = inplace ? input.complex() : spectrum.complex();
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    if (real) FFT(hipfftExecR2C(f, input.data(), freq));
    else FFT(hipfftExecC2C(f, input.complex(), freq, HIPFFT_FORWARD));
    // Preserve the intermediate spectrum for the direct CPU comparison.
    if (inplace)
        HIP(hipMemcpyAsync(spectrum.data(), input.data(), stored * sizeof(hipfftComplex),
                           hipMemcpyDeviceToDevice, stream));
    auto& restored = inplace ? input : result;
    if (real) FFT(hipfftExecC2R(b, freq, restored.data()));
    else FFT(hipfftExecC2C(b, freq, restored.complex(), HIPFFT_BACKWARD));
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP(hipGraphDestroy(graph));
    FFT(hipfftDestroy(f));
    FFT(hipfftDestroy(b));
    for (int pass = 0; pass < 2; ++pass) {
        std::vector<Complex> original(s.batch * s.size());
        for (int i = 0; i < s.batch * s.size(); ++i) {
            double x = ((i * 11 + pass * 5 + i / s.w) % 31 - 15) / 8.;
            double y = real ? 0 : ((i * 3 + pass * 17) % 29 - 12) / 16.;
            original[i] = {x, y};
            int offset = i / s.w * pitch + i % s.w * (real ? 1 : 2);
            input.data()[offset] = float(x);
            if (!real) input.data()[offset + 1] = float(y);
        }
        HIP(hipGraphLaunch(exec, stream));
        HIP(hipStreamSynchronize(stream));
        for (int batch = 0; batch < s.batch; ++batch) {
            const Complex* volume = original.data() + batch * s.size();
            for (int u = 0; u < s.d; ++u)
                for (int v = 0; v < s.h; ++v)
                    for (int k = 0; k < bins; ++k) {
                        int index = ((batch * s.d + u) * s.h + v) * bins + k;
                        const auto z = spectrum.complex()[index];
                        near({z.x, z.y}, dft(s, volume, u, v, k, -1), 2e-6 * s.size());
                    }
        }
        for (int i = 0; i < s.batch * s.size(); ++i) {
            int offset = i / s.w * pitch + i % s.w * (real ? 1 : 2);
            Complex actual{restored.data()[offset], real ? 0.f : restored.data()[offset + 1]};
            near(actual, original[i] * double(s.size()), 5e-6 * s.size());
            if (!inplace) {
                CHECK(input.data()[offset] == original[i].real());
                if (!real) CHECK(input.data()[offset + 1] == original[i].imag());
            }
        }
        input.bounds();
        spectrum.bounds();
        result.bounds();
    }
}

void invalid() {
    hipfftHandle plan{};
    CHECK(hipfftPlan3d(&plan, 4, 3, 8, HIPFFT_C2C) == HIPFFT_INVALID_SIZE);
    CHECK(hipfftPlan3d(&plan, 65536, 65536, 65536, HIPFFT_C2R) == HIPFFT_INVALID_SIZE);
    int dims[] = {4, 2, 8};
    CHECK(hipfftPlanMany(&plan, 3, dims, nullptr, 1, 64, nullptr, 1, 39, HIPFFT_R2C, 2)
          == HIPFFT_NOT_SUPPORTED);
    FFT(hipfftPlan3d(&plan, 4, 2, 8, HIPFFT_C2C));
    Buffer data(130);
    CHECK(hipfftExecC2C(plan, data.complex(), data.complex() + 1, HIPFFT_FORWARD) == HIPFFT_INVALID_VALUE);
    CHECK(hipfftExecC2C(plan, data.complex() + 3, data.complex() + 3, HIPFFT_FORWARD) == HIPFFT_INVALID_VALUE);
    FFT(hipfftDestroy(plan));
}
} // namespace

int main() {
    hipStream_t stream{};
    HIP(hipStreamCreate(&stream));
    for (auto shape : {Shape{4, 2, 8, 1}, Shape{2, 4, 8, 3}, Shape{4, 8, 1, 2},
                       Shape{4, 1, 1, 2}, Shape{8, 1, 4, 1}, Shape{1, 4, 2, 2}, Shape{1, 1, 1, 1}})
        for (bool real : {false, true})
            for (bool inplace : {false, true}) run(stream, shape, real, inplace);
    invalid();
    HIP(hipStreamDestroy(stream));
    std::puts("hipFFT 3D complex, real, batch, direct DFT and graph checks passed");
}
