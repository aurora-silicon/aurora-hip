// Replay the same captured sequence through ring wraparound. The CPU oracle
// keeps full, unrotated history and recomputes all scores independently.
#include <aurora/decode.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr); std::exit(1); \
} } while (false)
#define OK(expr) CHECK((expr) == hipSuccess)

template<class T> struct Buffer {
    T* p{};
    explicit Buffer(size_t count) { OK(hipMalloc(&p, count * sizeof(T))); }
    ~Buffer() { OK(hipFree(p)); }
    Buffer(const Buffer&) = delete;
    void upload(const T* x, size_t n) { OK(hipMemcpy(p, x, n * sizeof(T), hipMemcpyHostToDevice)); }
    void read(T* x, size_t n) { OK(hipMemcpy(x, p, n * sizeof(T), hipMemcpyDeviceToHost)); }
};

static void projection(hipStream_t stream) {
    constexpr int rows = 3, inner = 67, cols = 131;
    constexpr int words = (inner + 7) / 8, groups = (inner + 31) / 32;
    Buffer<float> x(rows * inner), scales(groups * cols), y(rows * cols);
    Buffer<unsigned> packed(words * cols);
    std::vector<float> input(rows * inner), factors(groups * cols), out(rows * cols);
    std::vector<unsigned> q(words * cols, 0u);
    for (int i = 0; i < rows * inner; ++i) input[i] = float(i % 19 - 9) / 8.f;
    for (int i = 0; i < groups * cols; ++i) factors[i] = float(i % 11) / 32.f;
    for (int i = 0; i < words * 8; ++i)
        for (int j = 0; j < cols; ++j)
            q[(i / 8) * cols + j] |= unsigned((i * 3 + j) % 16) << (4 * (i % 8));
    x.upload(input.data(), input.size());
    scales.upload(factors.data(), factors.size());
    packed.upload(q.data(), q.size());
    auto run = [&](float* dst, float beta) {
        return auroraLinearQ4(x.p, packed.p, scales.p, dst, rows, inner, cols, beta, stream);
    };
    CHECK(run(y.p + 1, 0) == hipErrorInvalidDevicePointer);
    OK(run(y.p, 0));
    OK(run(y.p, .5f));
    OK(hipStreamSynchronize(stream));
    y.read(out.data(), out.size());
    for (int row = 0; row < rows; ++row) {
        for (int j = 0; j < cols; ++j) {
            double ref = 0.;
            for (int i = 0; i < inner; ++i) {
                int code = (i * 3 + j) % 16;
                ref += input[row * inner + i] * (code < 8 ? code : code - 16)
                     * factors[(i / 32) * cols + j];
            }
            CHECK(out[row * cols + j] == 1.5 * ref);
        }
    }
    std::puts("Signed Q4 projection and residual passed");
}

// Independent byte-oriented oracle for ggml-org/llama.cpp (MIT) block_q4_0,
// block_q8_0 and block_q4_K. Read FP16 from the fixture, including its sign.
static float read_half(const unsigned char* p) {
    _Float16 value;
    std::memcpy(&value, p, 2);
    return float(value);
}

static void dequantize(const unsigned char* p, int bytes, float* weights) {
    float d = read_half(p);
    if (bytes == 18) {
        for (int j = 0; j < 16; ++j) {
            weights[j] = ((p[2+j] & 15) - 8) * d;
            weights[j+16] = ((p[2+j] >> 4) - 8) * d;
        }
    } else if (bytes == 34) {
        for (int j = 0; j < 32; ++j) {
            int q = p[2+j];
            weights[j] = (q < 128 ? q : q - 256) * d;
        }
    } else {
        float dmin = read_half(p + 2);
        const auto* scales = p + 4;
        for (int j = 0; j < 8; ++j) {
            int sc, mn;
            if (j < 4) {
                sc = scales[j] & 63;
                mn = scales[j+4] & 63;
            } else {
                sc = (scales[j+4] & 15) + 16 * (scales[j-4] >> 6);
                mn = (scales[j+4] >> 4) + 16 * (scales[j] >> 6);
            }
            for (int i = 0; i < 32; ++i) {
                int pair = p[16 + 32 * (j / 2) + i];
                int q = j % 2 ? pair >> 4 : pair & 15;
                weights[j*32+i] = d * sc * q - dmin * mn;
            }
        }
    }
}

static void ggml_projection(hipStream_t stream, int bytes, int rows, int blocks, int cols) {
    auto linear = bytes == 18 ? auroraLinearQ4_0 : bytes == 34 ? auroraLinearQ8_0 : auroraLinearQ4_K;
    int block = bytes == 144 ? 256 : 32;
    int inner = block * blocks;
    std::mt19937 rng(1234 + bytes);
    std::vector<unsigned> packed((cols * blocks * bytes + 3) / 4);
    for (auto& word : packed) word = rng();
    auto* data = reinterpret_cast<unsigned char*>(packed.data());
    std::vector<float> weights(cols * inner), input(rows * inner);
    // Dyadic inputs keep every partial sum exact, independent of reduction
    // order. Column zero exercises subnormal scales throughout the row.
    for (int i = 0; i < cols * blocks; ++i) {
        auto* p = data + i * bytes;
        _Float16 d = _Float16(i < blocks ? 0x1p-23f : (i % 2 ? -0.046875f : 0.03125f));
        std::memcpy(p, &d, 2);
        if (bytes == 144) {
            _Float16 dmin = _Float16(i < blocks ? 0x1p-24f : 0.015625f);
            std::memcpy(p + 2, &dmin, 2);
        }
        dequantize(p, bytes, weights.data() + i * block);
    }
    for (float& xi : input) xi = float(int(rng() % 7) - 3) / 8;
    std::vector<float> expected(rows * cols), output(rows * cols, std::numeric_limits<float>::quiet_NaN());
    for (int r = 0; r < rows; ++r)
        for (int j = 0; j < cols; ++j)
            for (int i = 0; i < inner; ++i)
                expected[r*cols+j] += input[r*inner+i] * weights[j*inner+i];

    Buffer<float> x(input.size()), y(output.size());
    Buffer<unsigned> w(packed.size() + 1);
    packed.insert(packed.begin(), 0xdeadbeefu);
    w.upload(packed.data(), packed.size());
    x.upload(input.data(), input.size());
    y.upload(output.data(), output.size());
    CHECK(linear(x.p, w.p+1, y.p, rows, inner-1, cols, 0, stream) == hipErrorInvalidValue);
    CHECK(linear(x.p, w.p+2, y.p, rows, inner, cols, 0, stream) == hipErrorInvalidDevicePointer);
    CHECK(linear(x.p, w.p+1, x.p, rows, inner, 1, 0, stream) == hipErrorInvalidValue);
    CHECK(linear(x.p, w.p+1, y.p, rows, inner, cols, INFINITY, stream) == hipErrorInvalidValue);
    for (int beta : {0, 1}) {
        hipGraph_t graph{};
        hipGraphExec_t exec{};
        OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        OK(linear(x.p, w.p+1, y.p, rows, inner, cols, beta, stream));
        OK(hipStreamEndCapture(stream, &graph));
        OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        OK(hipGraphDestroy(graph));
        for (int replay = 1; replay <= 2; ++replay) {
            OK(hipGraphLaunch(exec, stream));
            OK(hipStreamSynchronize(stream));
            y.read(output.data(), output.size());
            for (size_t i = 0; i < output.size(); ++i)
                CHECK(output[i] == (1 + replay * beta) * expected[i]);
        }
        OK(hipGraphExecDestroy(exec));
    }
}

int main() {
    constexpr int steps = 141, capacity = 67, h = 4, kv = 2, d = 19, pairs = 8;
    constexpr float scale = .25f;
    Buffer<float> query(h*d), key(kv*d), value(kv*d), out(h*d), freq(pairs);
    Buffer<float> keys(kv*capacity*d), values(kv*capacity*d);
    Buffer<int> pos(1);
    float omega[pairs], x[h*d], y[h*d];
    std::vector<float> k(steps*kv*d), v(k.size());
    for (int j = 0; j < pairs; ++j) omega[j] = std::pow(.5f, j);
    for (size_t i = 0; i < k.size(); ++i) {
        k[i] = std::sin(i * .123);
        v[i] = std::cos(i * .013);
    }
    freq.upload(omega, pairs);
    int cursor = 0;
    pos.upload(&cursor, 1);
    hipStream_t stream{};
    OK(hipStreamCreate(&stream));
    auto launch = [&](float* dst, int width) {
        return auroraDecode(query.p, key.p, value.p, keys.p, values.p, pos.p, freq.p, dst,
                            1, h, kv, capacity, width, pairs, scale, stream);
    };
    CHECK(launch(query.p, d) == hipErrorInvalidValue);
    CHECK(launch(out.p, 257) == hipErrorInvalidValue);
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    OK(launch(out.p, d));
    OK(hipStreamEndCapture(stream, &graph));
    OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    OK(hipGraphDestroy(graph));
    double worst = 0;
    for (int t = 0; t < steps; ++t) {
        for (int i = 0; i < h*d; ++i) x[i] = std::sin(.17 * i + .13 * t);
        query.upload(x, h*d);
        key.upload(k.data() + t*kv*d, kv*d);
        value.upload(v.data() + t*kv*d, kv*d);
        OK(hipGraphLaunch(exec, stream));
        OK(hipStreamSynchronize(stream));
        out.read(y, h*d);
        for (int i = 0; i < h; ++i) {
            int first = std::max(0, t + 1 - capacity);
            double scores[capacity], peak = -1.e300, mass = 0;
            for (int j = first; j <= t; ++j) {
                int base = (j * kv + i / (h / kv)) * d;
                double dot = 0;
                // Dot products depend only on the relative position j-t.
                for (int a = 0; a < pairs; ++a) {
                    double angle = (j-t) * double(omega[a]);
                    double s = std::sin(angle), c = std::cos(angle);
                    double u = k[base+2*a], w = k[base+2*a+1];
                    dot += x[i*d+2*a] * (u*c - w*s) + x[i*d+2*a+1] * (u*s + w*c);
                }
                for (int a = 2*pairs; a < d; ++a) dot += double(x[i*d+a]) * k[base+a];
                scores[j-first] = dot * scale;
                peak = std::max(peak, dot * scale);
            }
            for (int j = first; j <= t; ++j) mass += std::exp(scores[j-first] - peak);
            for (int a = 0; a < d; ++a) {
                double expected = 0;
                for (int j = first; j <= t; ++j)
                    expected += std::exp(scores[j-first] - peak) * v[(j*kv+i/(h/kv))*d+a] / mass;
                CHECK(std::isfinite(y[i*d+a]));
                worst = std::max(worst, std::abs(y[i*d+a] - expected));
            }
        }
    }
    pos.read(&cursor, 1);
    CHECK(cursor == steps);
    OK(hipGraphExecDestroy(exec));
    // The tied maximum crosses a stripe boundary. Its lower index must
    // win even though the other candidate lies in lane zero.
    Buffer<float> scores(259), table(259 * 3), next(3);
    Buffer<int> history(steps);
    std::vector<float> logits(259, -10.f), embeddings(259 * 3);
    logits[127] = logits[128] = -1.f;
    for (int i = 0; i < 259 * 3; ++i) embeddings[i] = float(i);
    scores.upload(logits.data(), logits.size());
    table.upload(embeddings.data(), embeddings.size());
    CHECK(auroraGreedy(scores.p, table.p, pos.p, history.p, table.p, 1, 259, 3, steps,
                       stream) == hipErrorInvalidValue);
    OK(auroraGreedy(scores.p, table.p, pos.p, history.p, next.p, 1, 259, 3, steps, stream));
    OK(hipStreamSynchronize(stream));
    int token;
    OK(hipMemcpy(&token, history.p + steps - 1, sizeof(int), hipMemcpyDeviceToHost));
    CHECK(token == 127);
    next.read(y, 3);
    for (int i = 0; i < 3; ++i) CHECK(y[i] == float(token * 3 + i));
    projection(stream);
    for (int bytes : {18, 34, 144})
        for (int rows : {1, 7, 16})
            ggml_projection(stream, bytes, rows, bytes == 144 ? 3 : 9, 13);
    ggml_projection(stream, 18, 1, 1, 262145);
    std::puts("GGML Q4_0, Q8_0, Q4_K exact projections and graph replay passed");
    OK(hipStreamDestroy(stream));
    std::printf("Cached attention %d tokens, %d slots, max error %.3g\n", steps, capacity, worst);
    CHECK(worst < 1.e-5);
}
