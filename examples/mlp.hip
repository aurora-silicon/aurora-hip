// Train a two-layer XOR classifier with full-batch gradient descent. Each
// sample occupies a column. The last feature in each layer is a constant 1
// so its weights serve as trainable biases.
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>

__global__ void activate(float* hidden, unsigned width) {
    unsigned j = threadIdx.x;
    unsigned i = blockIdx.x * (width + 1u) + j;
    if (j == width) hidden[i] = 1.0f;
    else hidden[i] = 2.0f / (1.0f + expf(-2.0f * hidden[i])) - 1.0f;
}

__global__ void predict(float* logits, const float* labels, float* delta) {
    unsigned i = threadIdx.x;
    float p = 1.0f / (1.0f + expf(-logits[i]));
    logits[i] = p;
    // Gradient of binary cross-entropy with respect to the logit.
    delta[i] = p - labels[i];
}

__global__ void backward(const float* weights, const float* hidden,
                         const float* delta, float* gradient) {
    unsigned j = threadIdx.x;
    unsigned i = blockIdx.x;
    float h = hidden[i * (blockDim.x + 1u) + j];
    gradient[i * blockDim.x + j] = weights[j] * delta[i] * (1.0f - h * h);
}

namespace {
constexpr int samples = 32, features = 3, width = 8, epochs = 32;
constexpr float step = -2.0f / samples;

#define CHECK(call) do { auto err = (call); if (err != 0) { \
    std::fprintf(stderr, "%s failed with status %d\n", #call, int(err)); std::exit(1); \
} } while (false)

struct Model {
    std::array<float, features * samples> x;
    std::array<float, samples> labels;
    std::array<float, width * features> w1;
    std::array<float, width + 1> w2;

    Model() {
        for (int i = 0; i < samples; ++i) {
            float jitter = 0.02f * (i / 4 - 3);
            x[features * i] = (i & 1 ? -1 : 1) + jitter;
            x[features * i + 1] = (i & 2 ? -1 : 1) - jitter;
            x[features * i + 2] = 1;
            labels[i] = (i & 1) ^ ((i >> 1) & 1);
        }
        for (int i = 0; i < width * features; ++i) w1[i] = ((7 * i + 3) % 19 - 9) / 10.0f;
        for (int i = 0; i <= width; ++i) w2[i] = ((13 * i + 1) % 23 - 11) / 10.0f;
    }
};

// Scalar reference accumulates gradients by sample in double precision.
std::array<double, samples> reference(const Model& model) {
    std::array<double, samples> p;
    double a[width][features], b[width + 1];
    for (int j = 0; j < width; ++j)
        for (int f = 0; f < features; ++f) a[j][f] = model.w1[f * width + j];
    std::copy(model.w2.begin(), model.w2.end(), b);
    for (int epoch = 0; epoch <= epochs; ++epoch) {
        double da[width][features]{}, db[width + 1]{};
        for (int i = 0; i < samples; ++i) {
            double h[width]{}, logit = b[width];
            for (int j = 0; j < width; ++j) {
                for (int f = 0; f < features; ++f) h[j] += a[j][f] * model.x[i * features + f];
                h[j] = std::tanh(h[j]);
                logit += b[j] * h[j];
            }
            p[i] = 1 / (1 + std::exp(-logit));
            double delta = p[i] - model.labels[i];
            db[width] += delta;
            for (int j = 0; j < width; ++j) {
                db[j] += delta * h[j];
                double grad = delta * b[j] * (1 - h[j] * h[j]);
                for (int f = 0; f < features; ++f) da[j][f] += grad * model.x[i * features + f];
            }
        }
        if (epoch == epochs) break;
        for (int j = 0; j <= width; ++j) b[j] += step * db[j];
        for (int j = 0; j < width; ++j)
            for (int f = 0; f < features; ++f) a[j][f] += step * da[j][f];
    }
    return p;
}

struct Buffer {
    float* data;
    explicit Buffer(size_t n) { CHECK(hipMalloc(&data, n * sizeof(float))); }
    template<size_t N> explicit Buffer(const std::array<float, N>& a) : Buffer(N) {
        CHECK(hipMemcpy(data, a.data(), N * sizeof(float), hipMemcpyHostToDevice));
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { CHECK(hipFree(data)); }
};

std::array<float, samples> train(const Model& model) {
    hipblasHandle_t handle;
    CHECK(hipblasCreate(&handle));
    Buffer x(model.x), labels(model.labels), a(model.w1), b(model.w2);
    Buffer h((width + 1) * samples), p(samples), delta(samples), dh(width * samples);
    constexpr float one = 1, zero = 0;
    constexpr auto N = HIPBLAS_OP_N, T = HIPBLAS_OP_T;
    for (int epoch = 0; epoch <= epochs; ++epoch) {
        CHECK(hipblasSgemm(handle, N, N, width, samples, features, &one, a.data, width,
                           x.data, features, &zero, h.data, width + 1));
        hipLaunchKernelGGL(activate, samples, width + 1, 0, nullptr, h.data, width);
        CHECK(hipGetLastError());
        CHECK(hipblasSgemm(handle, N, N, 1, samples, width + 1, &one, b.data, 1,
                           h.data, width + 1, &zero, p.data, 1));
        hipLaunchKernelGGL(predict, 1, samples, 0, nullptr, p.data, labels.data, delta.data);
        CHECK(hipGetLastError());
        if (epoch == epochs) break;

        // Both derivatives use the old weights. Update only after backprop.
        hipLaunchKernelGGL(backward, samples, width, 0, nullptr, b.data, h.data, delta.data, dh.data);
        CHECK(hipGetLastError());
        CHECK(hipblasSgemm(handle, N, T, 1, width + 1, samples, &step, delta.data, 1,
                           h.data, width + 1, &one, b.data, 1));
        CHECK(hipblasSgemm(handle, N, T, width, features, samples, &step, dh.data, width,
                           x.data, features, &one, a.data, width));
    }
    std::array<float, samples> probabilities;
    CHECK(hipMemcpy(probabilities.data(), p.data, samples * sizeof(float), hipMemcpyDeviceToHost));
    CHECK(hipblasDestroy(handle));
    return probabilities;
}
} // namespace

int main() {
    Model model;
    auto actual = train(model);
    auto expected = reference(model);
    int correct = 0;
    double max_error = 0;
    for (int i = 0; i < samples; ++i) {
        if (!std::isfinite(actual[i])) return 1;
        correct += (actual[i] >= 0.5f) == (model.labels[i] == 1);
        max_error = std::max(max_error, std::abs(actual[i] - expected[i]));
    }
    std::printf("XOR after %d epochs: %d/%d correct, max probability error vs CPU %.3g\n",
                epochs, correct, samples, max_error);
    return correct == samples && max_error < 2e-4 ? 0 : 1;
}
