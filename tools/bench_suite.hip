// Device-resident Aurora HIP / native ROCm comparison. From the repo root,
// with a shared Aurora build in $B and a private temporary directory $D:
// python3 tools/hipvk.py tools/bench_suite.hip "$D/suite.cpp"
// g++ -O3 -std=c++17 -Iinclude "$D/suite.cpp" -L"$B" -Wl,-rpath,"$B" -laurora_hipblas -laurora_miopen -laurora_hipfft -laurora_hipsparse -laurora_rocprim -laurora_hip -o "$D/vk"
// ln -s "$PWD/include/aurora" "$D/aurora"  # expose only the extension to AMD
// /opt/rocm/bin/hipcc -O3 --offload-arch=gfx1151 -I"$D" tools/bench_suite.hip src/decode.hip -lhipblas -lMIOpen -lhipfft -lhipsparse -o "$D/amd"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_complex.h>
#define HIPBLAS_USE_HIP_BFLOAT16
#include <hipblas/hipblas.h>
#define MIOPEN_BETA_API 1
#include <miopen/miopen.h>
#include <hipfft/hipfft.h>
#include <hipsparse/hipsparse.h>
#include <rocprim/device/device_radix_sort.hpp>
#include <rocprim/device/device_scan.hpp>
#include <rocprim/device/device_scan_by_key.hpp>
#include <aurora/decode.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

// All library success codes are zero.
#define OK(call)                                                                                   \
    do {                                                                                           \
        auto status_ = (call);                                                                     \
        if (int(status_) != 0) {                                                                   \
            std::fprintf(stderr, "%s:%d: %s returned %d\n", __FILE__, __LINE__, #call,             \
                         int(status_));                                                            \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (false)

__global__ void stream_copy(const float* a, float* c) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    c[i] = a[i];
}
__global__ void stream_mul(const float* a, float* c) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    c[i] = 3.0f * a[i];
}
__global__ void stream_add(const float* a, const float* b, float* c) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    c[i] = a[i] + b[i];
}
__global__ void stream_triad(const float* a, const float* b, float* c) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    c[i] = a[i] + 3.0f * b[i];
}

namespace {
constexpr float one = 1, zero = 0;
std::string current;

void check(int index, double actual, double expected, double tolerance = 0) {
    if (!(std::abs(actual - expected) <= tolerance)) {
        std::fprintf(stderr, "%s[%d]: got %.10g, expected %.10g (tolerance %g)\n", current.c_str(),
                     index, actual, expected, tolerance);
        std::exit(1);
    }
}

template <class T> struct Buffer {
    T* p{};
    size_t n;
    explicit Buffer(size_t count) : n(count) {
        if (n)
            OK(hipMalloc(&p, n * sizeof(T)));
    }
    explicit Buffer(const std::vector<T>& data) : Buffer(data.size()) {
        OK(hipMemcpy(p, data.data(), n * sizeof(T), hipMemcpyHostToDevice));
    }
    template <class F> Buffer(int count, F value) : Buffer(size_t(count)) {
        std::vector<T> data(n);
        for (int i = 0; i < count; ++i)
            data[i] = T(value(i));
        OK(hipMemcpy(p, data.data(), n * sizeof(T), hipMemcpyHostToDevice));
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() {
        if (p)
            OK(hipFree(p));
    }

    std::vector<T> read() const {
        std::vector<T> data(n);
        OK(hipMemcpy(data.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
        return data;
    }
    template <class F> void verify(F expected, double tolerance = 0) const {
        auto data = read();
        for (int i = 0; i < int(n); ++i)
            check(i, double(data[i]), double(expected(i)), tolerance);
    }
};

struct Work {
    double amount;
    const char* unit;
};
Work flops(double count) { return {count / 1e6, "TFLOP/s"}; }
Work bytes(double count) { return {count / 1e3, "GB/s"}; }

// Wall time includes submission and one device fence per batch. Exclude
// first-use compilation, planning, workspace allocation and host transfers.
template <class F> void measure(std::string label, Work work, int batch, F run) {
    using Clock = std::chrono::steady_clock;
    current = label;
    run();
    OK(hipDeviceSynchronize());
    auto sample = [&] {
        auto start = Clock::now();
        for (int i = 0; i < batch; ++i)
            run();
        OK(hipDeviceSynchronize());
        return std::chrono::duration<double, std::micro>(Clock::now() - start).count() / batch;
    };
    auto start = Clock::now();
    do {
        sample();
    } while (Clock::now() - start < std::chrono::milliseconds(150));
    double times[7];
    for (double& t : times)
        t = sample();
    std::sort(times, times + 7);
    std::printf("%-31s %12.3f us %11.5f %s\n", label.c_str(), times[3], work.amount / times[3],
                work.unit);
    std::fflush(stdout);
}

void streams() {
    constexpr int n = 1 << 24, blocks = n / 512;
    auto x = [](int i) { return float(i % 251 - 124); };
    auto y = [](int i) { return float(i % 127 - 61); };
    Buffer<float> a(n, x), b(n, y), c(n);
    measure("copy", bytes(8 * n), 8, [&] {
        stream_copy<<<blocks, 512>>>(a.p, c.p);
        OK(hipGetLastError());
    });
    c.verify(x);
    measure("mul", bytes(8 * n), 8, [&] {
        stream_mul<<<blocks, 512>>>(a.p, c.p);
        OK(hipGetLastError());
    });
    c.verify([&](int i) { return 3 * x(i); });
    measure("add", bytes(12 * n), 8, [&] {
        stream_add<<<blocks, 512>>>(a.p, b.p, c.p);
        OK(hipGetLastError());
    });
    c.verify([&](int i) { return x(i) + y(i); });
    measure("triad", bytes(12 * n), 8, [&] {
        stream_triad<<<blocks, 512>>>(a.p, b.p, c.p);
        OK(hipGetLastError());
    });
    c.verify([&](int i) { return x(i) + 3 * y(i); });
}

// Factor the signed dyadic inputs to check every element, including the
// large 4096-square case, with a single exact CPU reduction. Aurora supports
// BF16 inputs with FP32 output. FP16 stores round only after accumulation.
template <class T, class Out>
void gemm(hipblasHandle_t h, const char* name, hipDataType type, int m, int n, int k) {
    auto row = [](int i) { return (i % 13 - 5) / 8.f; };
    auto col = [](int j) { return (j % 11 - 4) / 8.f; };
    auto left = [](int t) { return t % 7 - 2; };
    auto right = [](int t) { return t % 5 - 1; };
    Buffer<T> a(m * k, [&](int i) { return row(i % m) * left(i / m); });
    Buffer<T> b(k * n, [&](int i) { return right(i % k) * col(i / k); });
    Buffer<Out> c(m * n);
    auto output = sizeof(Out) == 2 ? HIP_R_16F : HIP_R_32F;
    std::string label = std::string(name) + " " + std::to_string(m) + "x" + std::to_string(n) +
                        "x" + std::to_string(k);
    measure(label, flops(2.0 * m * n * k), m < 16 ? 16 : (m > 1024 ? 1 : 4), [&] {
        OK(hipblasGemmEx(h, HIPBLAS_OP_N, HIPBLAS_OP_N, m, n, k, &one, a.p, type, m, b.p, type, k,
                         &zero, c.p, output, m, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
    });
    int dot = 0;
    for (int t = 0; t < k; ++t)
        dot += left(t) * right(t);
    c.verify([&](int i) { return float(Out(row(i % m) * col(i / m) * dot)); });
}

void gemv(hipblasHandle_t h, hipblasOperation_t op) {
    constexpr int n = 4096;
    auto matrix = [](int i) { return (i % 53 - 26) / 16.f; };
    auto vector = [](int i) { return (i % 17 - 7) / 8.f; };
    Buffer<float> a(n * n, matrix), x(n, vector), y(n);
    bool trans = op == HIPBLAS_OP_T;
    measure(trans ? "Sgemv T" : "Sgemv N", bytes(4 * (n * n + 2 * n)), 8,
            [&] { OK(hipblasSgemv(h, op, n, n, &one, a.p, n, x.p, 1, &zero, y.p, 1)); });
    y.verify([&](int i) {
        double sum = 0;
        for (int j = 0; j < n; ++j)
            sum += matrix(trans ? j + i * n : i + j * n) * vector(j);
        return sum;
    });
}

void cgemm(hipblasHandle_t h) {
    constexpr int n = 512;
    auto left = [](int i) { return make_hipComplex((i % 13 - 5) / 8.f, (i % 7 - 2) / 4.f); };
    auto right = [](int i) { return make_hipComplex((i % 11 - 4) / 8.f, (i % 9 - 3) / 4.f); };
    Buffer<hipComplex> a(n * n, [&](int i) { return left(i % n); });
    Buffer<hipComplex> b(n * n, [&](int i) { return right(i / n); }), c(n * n);
    auto alpha = make_hipComplex(1, 0), beta = make_hipComplex(0, 0);
    measure("Cgemm 512", flops(8.0 * n * n * n), 4, [&] {
        OK(hipblasCgemm(h, HIPBLAS_OP_N, HIPBLAS_OP_N, n, n, n, &alpha, a.p, n, b.p, n, &beta, c.p,
                        n));
    });
    auto result = c.read();
    for (int i = 0; i < n * n; ++i) {
        auto x = left(i % n), y = right(i / n);
        check(i, result[i].x, n * (x.x * y.x - x.y * y.y));
        check(i, result[i].y, n * (x.x * y.y + x.y * y.x));
    }
}

void blas() {
    hipblasHandle_t h{};
    OK(hipblasCreate(&h));
    for (int n : {1024, 2048, 1000})
        gemm<float, float>(h, "FP32", HIP_R_32F, n, n, n);
    for (int n : {1024, 2048, 4096, 1000})
        gemm<__half, __half>(h, "FP16", HIP_R_16F, n, n, n);
    for (int n : {1024, 2048, 1000})
        gemm<hipblasBfloat16, float>(h, "BF16", HIP_R_16BF, n, n, n);
    for (int m : {8, 1})
        gemm<__half, __half>(h, "FP16", HIP_R_16F, m, 4096, 4096);
    gemv(h, HIPBLAS_OP_N);
    gemv(h, HIPBLAS_OP_T);
    cgemm(h);
    OK(hipblasDestroy(h));
}

struct Tensor {
    miopenTensorDescriptor_t d{};
    Tensor(int n, int c, int h, int w) {
        OK(miopenCreateTensorDescriptor(&d));
        OK(miopenSet4dTensorDescriptor(d, miopenFloat, n, c, h, w));
    }
    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;
    ~Tensor() { OK(miopenDestroyTensorDescriptor(d)); }
};

void convolution(miopenHandle_t h) {
    constexpr int side = 28, pixels = side * side, in = 64, out = 128;
    Tensor x(1, in, side, side), w(out, in, 3, 3), y(1, out, side, side);
    miopenConvolutionDescriptor_t conv{};
    OK(miopenCreateConvolutionDescriptor(&conv));
    OK(miopenInitConvolutionDescriptor(conv, miopenConvolution, 1, 1, 1, 1, 1, 1));
    auto input = [](int i) { return (i % 23 - 11) / 16.f; };
    auto weight = [](int i) { return (i % 13 - 6) / 16.f; };
    Buffer<float> a(in * pixels, input), b(out * in * 9, weight), c(out * pixels);
    size_t size = 0;
    OK(miopenConvolutionForwardGetWorkSpaceSize(h, w.d, x.d, conv, y.d, &size));
    Buffer<unsigned char> scratch(size);
    miopenConvAlgoPerf_t perf{};
    int found = 0;
    OK(miopenFindConvolutionForwardAlgorithm(h, x.d, a.p, w.d, b.p, conv, y.d, c.p, 1, &found,
                                             &perf, scratch.p, size, false));
    if (found != 1) {
        std::fprintf(stderr, "No MIOpen convolution algorithm found\n");
        std::exit(1);
    }
    // Algorithm selection may already have produced the right answer.
    OK(hipMemset(c.p, 0xff, c.n * sizeof(float)));
    measure("Conv2D 64->128 28x28", flops(2.0 * pixels * in * out * 9), 4, [&] {
        OK(miopenConvolutionForward(h, &one, x.d, a.p, w.d, b.p, conv, perf.fwd_algo, &zero, y.d,
                                    c.p, scratch.p, size));
    });
    c.verify(
        [&](int i) {
            double sum = 0;
            for (int channel = 0; channel < in; ++channel)
                for (int tap = 0; tap < 9; ++tap) {
                    int r = i / side % side + tap / 3 - 1, s = i % side + tap % 3 - 1;
                    if (r >= 0 && r < side && s >= 0 && s < side)
                        sum += input(channel * pixels + r * side + s) *
                               weight((i / pixels * in + channel) * 9 + tap);
                }
            return sum;
        },
        5e-5);
    OK(miopenDestroyConvolutionDescriptor(conv));
}

void layernorm(miopenHandle_t h) {
    constexpr int rows = 256, cols = 1024, n = rows * cols;
    constexpr float eps = 1.e-5f;
    Tensor d(rows, 1, 1, cols), p(1, 1, 1, cols), stats(rows, 1, 1, 1);
    auto x = [](int i) { return (i % 37 - 17) / 16.f; };
    auto scale = [](int i) { return (i % 9 + 1) / 8.f; };
    auto bias = [](int i) { return (i % 7 - 3) / 8.f; };
    Buffer<float> a(n, x), g(cols, scale), b(cols, bias), y(n), mean(rows), inv(rows);
    measure("LayerNorm 256x1024", bytes(8 * (n + cols + rows)), 32, [&] {
        OK(miopenLayerNormForward(h, MIOPEN_WEIGHT_BIAS, d.d, a.p, p.d, g.p, p.d, b.p, eps, 3, d.d,
                                  y.p, stats.d, mean.p, stats.d, inv.p));
    });
    auto m = mean.read(), r = inv.read(), result = y.read();
    for (int row = 0; row < rows; ++row) {
        double mu = 0, var = 0;
        int start = row * cols;
        for (int j = 0; j < cols; ++j)
            mu += x(start + j);
        mu /= cols;
        for (int j = 0; j < cols; ++j) {
            double delta = x(start + j) - mu;
            var += delta * delta;
        }
        double rs = 1 / std::sqrt(var / cols + eps);
        check(row, m[row], mu, 1e-5);
        check(row, r[row], rs, 1e-5);
        for (int j = 0; j < cols; ++j)
            check(start + j, result[start + j], (x(start + j) - mu) * rs * scale(j) + bias(j),
                  2e-5);
    }
}

void softmax(miopenHandle_t h) {
    constexpr int rows = 256, cols = 4096, n = rows * cols;
    Tensor d(rows, cols, 1, 1);
    auto x = [](int i) { return (i % 47 - 23) / 8.f; };
    Buffer<float> a(n, x), y(n);
    measure("Softmax 256x4096", bytes(8 * n), 16, [&] {
        OK(miopenSoftmaxForward_V2(h, &one, d.d, a.p, &zero, d.d, y.p, MIOPEN_SOFTMAX_ACCURATE,
                                   MIOPEN_SOFTMAX_MODE_INSTANCE));
    });
    auto result = y.read();
    for (int start = 0; start < n; start += cols) {
        double sum = 0;
        for (int j = 0; j < cols; ++j)
            sum += std::exp(double(x(start + j)));
        for (int j = 0; j < cols; ++j)
            check(start + j, result[start + j], std::exp(double(x(start + j))) / sum, 2e-8);
    }
}

void fft(bool matrix) {
    int width = matrix ? 256 : 1024, n = 256 * width;
    hipfftHandle plan{};
    if (matrix)
        OK(hipfftPlan2d(&plan, 256, width, HIPFFT_C2C));
    else
        OK(hipfftPlan1d(&plan, width, HIPFFT_C2C, 256));
    // Shifted complex impulses give a closed-form DFT for every output bin.
    // Different shifts and amplitudes distinguish batches and axis order.
    auto shift = [=](int row) { return (17 * row + 3) % width; };
    auto amp = [](int row) { return std::complex<double>(1 + row % 5, row % 7 - 3); };
    std::vector<hipfftComplex> input(n);
    for (int row = 0; row < 256; ++row) {
        if (matrix && row != 11 && row != 77)
            continue;
        auto v = amp(row);
        input[row * width + shift(row)] = make_hipComplex(float(v.real()), float(v.imag()));
    }
    Buffer<hipfftComplex> a(input), b(n);
    measure(matrix ? "C2C 2D 256x256" : "C2C 1D 256x1024", bytes(16 * n), 8,
            [&] { OK(hipfftExecC2C(plan, a.p, b.p, HIPFFT_FORWARD)); });
    auto result = b.read();
    for (int i = 0; i < n; ++i) {
        auto term = [&](int row) {
            int phase = (i % width) * shift(row) + (matrix ? (i / width) * row : 0);
            return amp(row) * std::polar(1., -2 * std::acos(-1.) * (phase % width) / width);
        };
        auto ref = matrix ? term(11) + term(77) : term(i / width);
        check(i, result[i].x, ref.real(), 3e-5);
        check(i, result[i].y, ref.imag(), 3e-5);
    }
    OK(hipfftDestroy(plan));
}

void spmv() {
    constexpr int n = 16384, width = 16, nnz = n * width;
    auto column = [](int i) { return (i / width * 37) % (n - width + 1) + i % width; };
    auto value = [](int i) { return (i % 13 + 1) / 8.f; };
    auto input = [](int i) { return (i % 23 - 11) / 8.f; };
    Buffer<int> rows(n + 1, [](int i) { return i * width; }), cols(nnz, column);
    Buffer<float> vals(nnz, value), x(n, input), y(n);
    hipsparseHandle_t h{};
    hipsparseSpMatDescr_t a{};
    hipsparseDnVecDescr_t dx{}, dy{};
    OK(hipsparseCreate(&h));
    OK(hipsparseCreateCsr(&a, n, n, nnz, rows.p, cols.p, vals.p, HIPSPARSE_INDEX_32I,
                          HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_BASE_ZERO, HIP_R_32F));
    OK(hipsparseCreateDnVec(&dx, n, x.p, HIP_R_32F));
    OK(hipsparseCreateDnVec(&dy, n, y.p, HIP_R_32F));
    constexpr auto op = HIPSPARSE_OPERATION_NON_TRANSPOSE;
    constexpr auto alg = HIPSPARSE_SPMV_ALG_DEFAULT;
    size_t size = 0;
    OK(hipsparseSpMV_bufferSize(h, op, &one, a, dx, &zero, dy, HIP_R_32F, alg, &size));
    Buffer<unsigned char> scratch(size);
    OK(hipsparseSpMV_preprocess(h, op, &one, a, dx, &zero, dy, HIP_R_32F, alg, scratch.p));
    measure("CSR SpMV 16384x16 nnz", bytes(4 * (2 * nnz + 3 * n + 1)), 32,
            [&] { OK(hipsparseSpMV(h, op, &one, a, dx, &zero, dy, HIP_R_32F, alg, scratch.p)); });
    y.verify([&](int i) {
        double sum = 0;
        for (int j = i * width; j < (i + 1) * width; ++j)
            sum += value(j) * input(column(j));
        return sum;
    });
    OK(hipsparseDestroyDnVec(dx));
    OK(hipsparseDestroyDnVec(dy));
    OK(hipsparseDestroySpMat(a));
    OK(hipsparseDestroy(h));
}

void decode(int length) {
    constexpr int heads = 16, kv = 4, d = 64, stride = kv * d;
    int count = length * stride;
    auto query = [](int i) { return (i % 17 - 8) / 16.f; };
    auto key = [](int i) { return (i % 31 - 15) / 16.f; };
    auto value = [](int i) { return (i % 47 - 21) / 16.f; };
    // Supply a different token at every step, wrapping the input in sync
    // with the ring. The full window is populated even on the first launch.
    Buffer<float> q(heads * d, query), k(count, key), v(count, value), out(heads * d);
    std::vector<float> keys(count), values(count);
    auto cacheIndex = [=](int i) { return (i % stride / d * length + i / stride) * d + i % d; };
    for (int i = 0; i < count; ++i) {
        keys[cacheIndex(i)] = -key(i);
        values[cacheIndex(i)] = -value(i);
    }
    Buffer<float> dk(keys), dv(values);
    Buffer<int> pos(1, [=](int) { return length; });
    int steps = 0;
    measure("Decode KV " + std::to_string(length), bytes(8 * count), 16, [&] {
        int offset = (steps++ % length) * stride;
        OK(auroraDecode(q.p, k.p + offset, v.p + offset, dk.p, dv.p, pos.p, nullptr, out.p, 1,
                        heads, kv, length, d, 0, .125f, nullptr));
    });
    check(0, pos.read()[0], length + steps);
    for (int i = 0; i < std::min(length, steps) * stride; ++i) {
        keys[cacheIndex(i)] = key(i);
        values[cacheIndex(i)] = value(i);
    }
    dk.verify([&](int i) { return keys[i]; });
    dv.verify([&](int i) { return values[i]; });
    auto result = out.read();
    for (int h = 0; h < heads; ++h) {
        double sum[d]{}, mass = 0;
        for (int t = 0; t < length; ++t) {
            int start = (h / (heads / kv) * length + t) * d;
            double dot = 0;
            for (int j = 0; j < d; ++j)
                dot += query(h * d + j) * keys[start + j];
            double weight = std::exp(dot * .125);
            for (int j = 0; j < d; ++j)
                sum[j] += weight * values[start + j];
            mass += weight;
        }
        for (int j = 0; j < d; ++j)
            check(h * d + j, result[h * d + j], sum[j] / mass, 1e-5);
    }
}

void linear(int cols) {
    constexpr int k = 4096;
    auto x = [](int i) { return (i % 17 - 7) / 8.f; };
    auto scale = [](int i) { return (i % 7 + 1) / 16.f; };
    auto word = [](int i) { return unsigned(i) * 2654435761u + 0xdeadbeefu; };
    int words = k * cols / 8, scales = k * cols / 32;
    Buffer<float> a(k, x), s(scales, scale), y(cols);
    Buffer<unsigned> packed(words, word);
    // Count actual packed weights plus one FP32 scale per 32 weights.
    measure("LinearQ4 1x4096x" + std::to_string(cols), bytes(4 * (words + scales)), 8,
            [&] { OK(auroraLinearQ4(a.p, packed.p, s.p, y.p, 1, k, cols, 0, nullptr)); });
    y.verify([&](int j) {
        double sum = 0;
        for (int i = 0; i < k; ++i) {
            int nibble = (word(i / 8 * cols + j) >> (4 * (i % 8))) & 15;
            sum += x(i) * (nibble >= 8 ? nibble - 16 : nibble) * scale(i / 32 * cols + j);
        }
        return sum;
    });
}

void scan() {
    constexpr int n = 1 << 22;
    auto x = [](int i) { return float(i % 7 - 2); };
    Buffer<float> a(n, x), b(n);
    auto test = [&](const char* label, auto run) {
        size_t size = 0;
        OK(run(nullptr, size));
        Buffer<unsigned char> scratch(size);
        // Both scan variants share the destination on AMD.
        OK(hipMemset(b.p, 0xff, b.n * sizeof(float)));
        measure(label, bytes(8 * n), 8, [&] { OK(run(scratch.p, size)); });
        int sum = 0;
        b.verify([&](int i) { return sum += int(x(i)); });
    };
    // Aurora's plain scan only accepts integers. A single constant-key
    // segment computes the same FP32 inclusive sum. Time that API on both
    // devices, counting only float payload, and report AMD's plain scan too.
    Buffer<unsigned> keys(n, [](int) { return 0u; });
    test("Inclusive scan 4194304 (1 key)", [&](void* tmp, size_t& size) {
        return rocprim::inclusive_scan_by_key(tmp, size, keys.p, a.p, b.p, n);
    });
#if defined(__HIP_PLATFORM_AMD__)
    test("Inclusive scan 4194304",
         [&](void* tmp, size_t& size) { return rocprim::inclusive_scan(tmp, size, a.p, b.p, n); });
#endif
}

void radix() {
    constexpr int n = 1 << 20;
    std::vector<unsigned> keys(n);
    for (int i = 0; i < n; ++i)
        keys[i] = unsigned(i) * 2654435761u;
    Buffer<unsigned> a(keys), b(n);
    size_t size = 0;
    OK(rocprim::radix_sort_keys(nullptr, size, a.p, b.p, n));
    Buffer<unsigned char> scratch(size);
    measure("Radix sort 1048576", bytes(8 * n), 4,
            [&] { OK(rocprim::radix_sort_keys(scratch.p, size, a.p, b.p, n)); });
    std::sort(keys.begin(), keys.end());
    b.verify([&](int i) { return keys[i]; });
}
} // namespace

int main() {
    hipDeviceProp_t props{};
    OK(hipGetDeviceProperties(&props, 0));
    std::printf("%s | median of 7 batches | effective decimal rates\n", props.name);
    streams();
    blas();
    miopenHandle_t h{};
    OK(miopenCreate(&h));
    convolution(h);
    layernorm(h);
    softmax(h);
    OK(miopenDestroy(h));
    fft(false);
    fft(true);
    spmv();
    decode(512);
    decode(2048);
    linear(4096);
    linear(24576);
    scan();
    radix();
    std::puts("All outputs verified.");
}
