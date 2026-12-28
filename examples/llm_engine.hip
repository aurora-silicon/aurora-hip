// Batch-one Llama-style inference. See docs/llm-engine.md for the model,
// verification tolerances and timing boundaries.
#include "device_buffer.hpp"
#include <aurora/decode.h>
#include <aurora/flash_attn.h>
#include <hipblas/hipblas.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <random>

__global__ void embed_prompt(const int* ids, const float* table, __half* x, unsigned width) {
    unsigned row = blockIdx.x;
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x)
        x[row * width + i] = __float2half_rn(table[unsigned(ids[row]) * width + i]);
}

template<class T>
__global__ void normalize_rows(const T* x, const float* gain, T* y, unsigned width) {
    __shared__ float sums[128];
    unsigned lane = threadIdx.x;
    unsigned base = blockIdx.x * width;
    float sum = 0.0f;
    for (unsigned j = lane; j < width; j += 128u) {
        float a = float(x[base + j]);
        sum += a * a;
    }
    sums[lane] = sum;
    __syncthreads();
    for (unsigned step = 64u; step > 0u; step >>= 1u) {
        if (lane < step) sums[lane] += sums[lane + step];
        __syncthreads();
    }
    float inv = rsqrtf(sums[0] / float(width) + 1e-5f);
    for (unsigned j = lane; j < width; j += 128u)
        y[base + j] = T(float(x[base + j]) * inv * gain[j]);
}

template<class T>
__global__ void swiglu(T* gate, const T* up, unsigned count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        float g = float(gate[i]);
        gate[i] = T(g * float(up[i]) / (1.0f + expf(-g)));
    }
}

// Rotate adjacent pairs while transposing token-major projections. Flash
// consumes compact half tensors, decode needs a larger pitch and FP32.
__global__ void prepare_heads(const __half* q, const __half* k, const __half* v,
    const float* freq, __half* qh, __half* kh, __half* vh, float* keys, float* values,
    unsigned heads, unsigned kv, unsigned dim, unsigned seq, unsigned capacity) {
    unsigned row = blockIdx.x;
    unsigned h = blockIdx.y;
    unsigned j = threadIdx.x * 2u;
    unsigned dst = (h * seq + row) * dim + j;
    unsigned src = (row * heads + h) * dim + j;
    float s, c;
    sincosf(float(row) * freq[j / 2u], &s, &c);
    float a = __half2float(q[src]), b = __half2float(q[src + 1u]);
    qh[dst] = __float2half_rn(a * c - b * s);
    qh[dst + 1u] = __float2half_rn(a * s + b * c);
    if (h < kv) {
        unsigned i = (row * kv + h) * dim + j;
        unsigned p = (h * capacity + row) * dim + j;
        float x = __half2float(k[i]), y = __half2float(k[i + 1u]);
        __half lo = __float2half_rn(x * c - y * s);
        __half hi = __float2half_rn(x * s + y * c);
        kh[dst] = lo;
        kh[dst + 1u] = hi;
        keys[p] = __half2float(lo);
        keys[p + 1u] = __half2float(hi);
        for (unsigned t = 0u; t < 2u; ++t) {
            vh[dst + t] = v[i + t];
            values[p + t] = __half2float(v[i + t]);
        }
    }
}

__global__ void merge_heads(const __half* src, __half* dst, unsigned heads, unsigned dim,
                            unsigned seq) {
    unsigned h = blockIdx.y, row = blockIdx.x, j = threadIdx.x;
    dst[(row * heads + h) * dim + j] = src[(h * seq + row) * dim + j];
}

// Rewind by restoring the cursors and re-selecting the prompt's prediction.
// Old continuation slots remain invisible until overwritten.
__global__ void start_decode(const __half* last, float* logits, int* positions,
                             unsigned layers, int seq, unsigned vocab) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < layers) positions[i] = seq;
    if (i < vocab) logits[i] = __half2float(last[i]);
}

__global__ void save_logits(const float* logits, float* trace, const int* positions,
                            unsigned seq, unsigned vocab) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < vocab) trace[(unsigned(positions[0]) - seq) * vocab + i] = logits[i];
}

namespace {
using Vec = std::vector<double>;
enum Format { Q4_K, Q8_0 };
const char* name(Format f) { return f == Q4_K ? "Q4_K" : "Q8_0"; }

struct Config {
    int layers, heads, kv, dim, ffn, vocab, prompt, steps;
    int width() const { return heads * dim; }
    int kvWidth() const { return kv * dim; }
    int capacity() const { return prompt + steps; }
};

template<class T> void upload(Buffer<T>& dst, const std::vector<T>& src) {
    CHECK(hipMemcpy(dst.ptr, src.data(), src.size() * sizeof(T), hipMemcpyHostToDevice));
}

template<class T> std::vector<T> readback(const T* src, size_t count) {
    std::vector<T> host(count);
    CHECK(hipMemcpy(host.data(), src, count * sizeof(T), hipMemcpyDeviceToHost));
    return host;
}

struct Tensor {
    std::vector<float> host;
    Buffer<float> device;

    Tensor(int n, std::mt19937& rng, bool norm) : host(n), device(n) {
        for (auto& a : host) {
            float r = (int(rng() % 257) - 128) / 128.f;
            a = norm ? 1.f + r / 8 : r;
        }
        upload(device, host);
    }
};

// Start from signed bytes with exactly representable FP16 group scales.
// Q8_0 preserves these weights. Q4_K takes the midpoint of each 16-code
// bin. Keep the mathematical weights before packing for the CPU oracle.
struct Matrix {
    int in, out;
    Format format;
    Buffer<__half> dense;
    Buffer<unsigned> packed;
    Vec full, quant;

    static int wordCount(int elements, Format f) {
        // Both model shapes contain whole 256-weight superblocks.
        return elements / 256 * (f == Q4_K ? 144 : 8 * 34) / 4;
    }

    Matrix(int n, int m, Format f, std::mt19937& rng, bool verify)
        : in(n), out(m), format(f), dense(n * m),
          packed(wordCount(n * m, f)) {
        std::vector<__half> w(n * m);
        std::vector<unsigned> words(wordCount(n * m, f));
        auto* p = reinterpret_cast<unsigned char*>(words.data());
        // The unscaled samples have standard deviation about 375. Round
        // to a power of two so even the largest byte product fits exactly.
        float unit = std::exp2(std::round(std::log2(0.65f / (375.f * std::sqrt(float(n))))));
        if (verify) {
            full.resize(n * m);
            quant.resize(n * m);
        }
        for (int base = 0; base < n * m; base += 256) {
            if (f == Q4_K) {
                __half header[] = {__half(2 * unit), __half(16 * unit)};
                std::memcpy(p, header, 4);
            }
            for (int g = 0; g < 8; ++g) {
                int mult = (rng() & 1) ? 4 : 6;
                __half d = __half(unit * mult);
                if (f == Q8_0) {
                    std::memcpy(p + g * 34, &d, 2);
                } else {
                    // GGML stores eight 6-bit scales and minima in 12 bytes.
                    // 2*unit*s*q - 16*unit*m == d*(16*q - 120).
                    int s = 8 * mult, m = 15 * mult / 2;
                    auto* a = p + 4;
                    if (g < 4) {
                        a[g] = s;
                        a[g + 4] = m;
                    } else {
                        a[g - 4] |= (s >> 4) << 6;
                        a[g] |= (m >> 4) << 6;
                        a[g + 4] = (s & 15) | ((m & 15) << 4);
                    }
                }
                for (int j = 0; j < 32; ++j) {
                    int idx = base + 32 * g + j;
                    int code = int(rng() & 255);
                    int value = code - 128;
                    w[idx] = __half(value * float(d));
                    if (f == Q8_0)
                        p[g * 34 + 2 + j] = static_cast<unsigned char>(value);
                    else
                        p[16 + (g / 2) * 32 + j] |= (code >> 4) << (4 * (g % 2));
                    if (verify) {
                        full[idx] = double(w[idx]);
                        quant[idx] = double(d) * (f == Q8_0 ? value : (code / 16) * 16 - 120);
                    }
                }
            }
            p += f == Q4_K ? 144 : 272;
        }
        upload(dense, w);
        upload(packed, words);
    }

    // Column-major BLAS sees Y^T = W X^T. beta=1 folds in the residual.
    void prefill(hipblasHandle_t blas, int rows, const __half* x, __half* y, float beta = 0) const {
        const float one = 1;
        CHECK(hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, out, rows, in, &one,
                            dense.ptr, HIP_R_16F, in, x, HIP_R_16F, in, &beta,
                            y, HIP_R_16F, out, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
    }

    void decode(hipStream_t stream, const float* x, float* y, float beta = 0) const {
        auto project = format == Q4_K ? auroraLinearQ4_K : auroraLinearQ8_0;
        CHECK(project(x, packed.ptr, y, 1, in, out, beta, stream));
    }

    Vec reference(const Vec& x, bool decode) const {
        const auto& w = decode ? quant : full;
        Vec y(out);
        for (int i = 0; i < out; ++i)
            for (int j = 0; j < in; ++j)
                y[i] += x[j] * w[i * in + j];
        return y;
    }
};

struct Layer {
    Tensor attnNorm, ffnNorm;
    Matrix q, k, v, o, gate, up, down;
    Buffer<float> keys, values;

    Layer(Config c, Format f, std::mt19937& rng, bool verify)
        : attnNorm(c.width(), rng, true), ffnNorm(c.width(), rng, true),
          q(c.width(), c.width(), f, rng, verify), k(c.width(), c.kvWidth(), f, rng, verify),
          v(c.width(), c.kvWidth(), f, rng, verify), o(c.width(), c.width(), f, rng, verify),
          gate(c.width(), c.ffn, f, rng, verify), up(c.width(), c.ffn, f, rng, verify),
          down(c.ffn, c.width(), f, rng, verify),
          keys(c.capacity() * c.kvWidth()), values(c.capacity() * c.kvWidth()) {}
};

template<class T> struct Workspace {
    Buffer<T> x, norm, q, k, v, attn, gate, up, logits;
    Workspace(Config c, int rows)
        : x(rows * c.width()), norm(rows * c.width()), q(rows * c.width()),
          k(rows * c.kvWidth()), v(rows * c.kvWidth()), attn(rows * c.width()),
          gate(rows * c.ffn), up(rows * c.ffn), logits(c.vocab) {}
};

struct Engine {
    Config c;
    Format format;
    bool verify;
    std::mt19937 rng{2026};
    Tensor embeddings, finalNorm;
    Matrix lm;
    std::deque<Layer> layers;
    Workspace<__half> p;
    Workspace<float> d;
    Buffer<__half> qh, kh, vh, ah;
    Buffer<float> freq, trace;
    Buffer<int> ids, positions, history;
    std::vector<int> prompt;
    hipStream_t stream;
    hipblasHandle_t blas;
    hipGraphExec_t graph{};

    Engine(Config config, Format f, bool check)
        : c(config), format(f), verify(check), embeddings(c.vocab * c.width(), rng, false),
          finalNorm(c.width(), rng, true), lm(c.width(), c.vocab, f, rng, check),
          p(c, c.prompt), d(c, 1), qh(c.prompt * c.width()), kh(c.prompt * c.kvWidth()),
          vh(c.prompt * c.kvWidth()), ah(c.prompt * c.width()), freq(c.dim / 2),
          trace(check ? (c.steps + 1) * c.vocab : 0), ids(c.prompt), positions(c.layers),
          history(c.capacity()), prompt(c.prompt) {
        for (int i = 0; i < c.layers; ++i) layers.emplace_back(c, f, rng, check);
        for (auto& id : prompt) id = rng() % c.vocab;
        upload(ids, prompt);
        std::vector<float> frequencies(c.dim / 2);
        for (int i = 0; i < c.dim / 2; ++i)
            frequencies[i] = std::pow(500000., -2. * i / c.dim);
        upload(freq, frequencies);
        CHECK(hipStreamCreate(&stream));
        CHECK(hipblasCreate(&blas));
        CHECK(hipblasSetStream(blas, stream));
    }

    ~Engine() {
        if (graph) CHECK(hipGraphExecDestroy(graph));
        CHECK(hipblasDestroy(blas));
        CHECK(hipStreamDestroy(stream));
    }

    void selectToken() {
        if (verify)
            CHECK(hipLaunchKernelGGL(save_logits, (c.vocab + 255) / 256, 256, 0, stream,
                                      d.logits.ptr, trace.ptr, positions.ptr, c.prompt, c.vocab));
        CHECK(auroraGreedy(d.logits.ptr, embeddings.device.ptr, positions.ptr, history.ptr,
                           d.x.ptr, 1, c.vocab, c.width(), c.capacity(), stream));
    }

    void rewind(int seq) {
        CHECK(hipLaunchKernelGGL(start_decode, (std::max(c.layers, c.vocab) + 255) / 256,
                                  256, 0, stream, p.logits.ptr, d.logits.ptr, positions.ptr,
                                  c.layers, seq, c.vocab));
        selectToken();
    }

    void prefill(int seq) {
        int w = c.width();
        CHECK(hipLaunchKernelGGL(embed_prompt, seq, 128, 0, stream,
                                  ids.ptr, embeddings.device.ptr, p.x.ptr, w));
        for (auto& l : layers) {
            CHECK(hipLaunchKernelGGL(normalize_rows<__half>, seq, 128, 0, stream,
                                      p.x.ptr, l.attnNorm.device.ptr, p.norm.ptr, w));
            l.q.prefill(blas, seq, p.norm.ptr, p.q.ptr);
            l.k.prefill(blas, seq, p.norm.ptr, p.k.ptr);
            l.v.prefill(blas, seq, p.norm.ptr, p.v.ptr);
            CHECK(hipLaunchKernelGGL(prepare_heads, dim3(seq, c.heads), c.dim / 2, 0, stream,
                                      p.q.ptr, p.k.ptr, p.v.ptr, freq.ptr, qh.ptr, kh.ptr, vh.ptr,
                                      l.keys.ptr, l.values.ptr, c.heads, c.kv, c.dim, seq, c.capacity()));
            CHECK(auroraFlashAttentionFP16(qh.ptr, kh.ptr, vh.ptr, ah.ptr, 1, c.heads,
                                           c.kv, seq, c.dim, 0.f, 1, stream));
            CHECK(hipLaunchKernelGGL(merge_heads, dim3(seq, c.heads), c.dim, 0, stream,
                                      ah.ptr, p.attn.ptr, c.heads, c.dim, seq));
            l.o.prefill(blas, seq, p.attn.ptr, p.x.ptr, 1);
            CHECK(hipLaunchKernelGGL(normalize_rows<__half>, seq, 128, 0, stream,
                                      p.x.ptr, l.ffnNorm.device.ptr, p.norm.ptr, w));
            l.gate.prefill(blas, seq, p.norm.ptr, p.gate.ptr);
            l.up.prefill(blas, seq, p.norm.ptr, p.up.ptr);
            CHECK(hipLaunchKernelGGL(swiglu<__half>, (seq * c.ffn + 255) / 256, 256, 0, stream,
                                      p.gate.ptr, p.up.ptr, seq * c.ffn));
            l.down.prefill(blas, seq, p.gate.ptr, p.x.ptr, 1);
        }
        CHECK(hipLaunchKernelGGL(normalize_rows<__half>, 1, 128, 0, stream,
                                  p.x.ptr + (seq - 1) * w, finalNorm.device.ptr, p.norm.ptr, w));
        lm.prefill(blas, 1, p.norm.ptr, p.logits.ptr);
        rewind(seq);
    }

    void decode() {
        int w = c.width();
        for (int i = 0; i < c.layers; ++i) {
            auto& l = layers[i];
            CHECK(hipLaunchKernelGGL(normalize_rows<float>, 1, 128, 0, stream,
                                      d.x.ptr, l.attnNorm.device.ptr, d.norm.ptr, w));
            l.q.decode(stream, d.norm.ptr, d.q.ptr);
            l.k.decode(stream, d.norm.ptr, d.k.ptr);
            l.v.decode(stream, d.norm.ptr, d.v.ptr);
            // Each call advances exactly one layer's cursor. Replaying a graph
            // never changes its pointer arguments or reuses a host position.
            CHECK(auroraDecode(d.q.ptr, d.k.ptr, d.v.ptr, l.keys.ptr, l.values.ptr,
                               positions.ptr + i, freq.ptr, d.attn.ptr, 1, c.heads, c.kv,
                               c.capacity(), c.dim, c.dim / 2, 1.f / std::sqrt(float(c.dim)), stream));
            l.o.decode(stream, d.attn.ptr, d.x.ptr, 1);
            CHECK(hipLaunchKernelGGL(normalize_rows<float>, 1, 128, 0, stream,
                                      d.x.ptr, l.ffnNorm.device.ptr, d.norm.ptr, w));
            l.gate.decode(stream, d.norm.ptr, d.gate.ptr);
            l.up.decode(stream, d.norm.ptr, d.up.ptr);
            CHECK(hipLaunchKernelGGL(swiglu<float>, (c.ffn + 255) / 256, 256, 0, stream,
                                      d.gate.ptr, d.up.ptr, c.ffn));
            l.down.decode(stream, d.gate.ptr, d.x.ptr, 1);
        }
        CHECK(hipLaunchKernelGGL(normalize_rows<float>, 1, 128, 0, stream,
                                  d.x.ptr, finalNorm.device.ptr, d.norm.ptr, w));
        lm.decode(stream, d.norm.ptr, d.logits.ptr);
        selectToken();
    }

    void capture() {
        hipGraph_t captured;
        CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        decode();
        CHECK(hipStreamEndCapture(stream, &captured));
        CHECK(hipGraphInstantiate(&graph, captured, nullptr, nullptr, 0));
        CHECK(hipGraphDestroy(captured));
    }

    void generate(bool replay) {
        for (int i = 0; i < c.steps; ++i) {
            if (replay) CHECK(hipGraphLaunch(graph, stream));
            else decode();
        }
        CHECK(hipStreamSynchronize(stream));
    }
};

// The scalar reference processes even the prompt one token at a time. It
// never consumes GPU results or rounds intermediate activations to half.
Vec normalize(const Vec& x, const Tensor& gain) {
    double sum = 0;
    for (double a : x) sum += a * a;
    double rms = std::sqrt(sum / x.size() + 1e-5);
    Vec y(x.size());
    for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] * gain.host[i] / rms;
    return y;
}

struct Cache {
    std::vector<Vec> keys, values;

    Vec attention(Config c, Vec q, Vec k, Vec v) {
        int pos = int(keys.size());
        for (Vec* x : {&q, &k}) {
            for (int i = 0; i < int(x->size()); i += 2) {
                double angle = pos * std::pow(500000., -double(i % c.dim) / c.dim);
                double a = (*x)[i], b = (*x)[i + 1];
                (*x)[i] = a * std::cos(angle) - b * std::sin(angle);
                (*x)[i + 1] = a * std::sin(angle) + b * std::cos(angle);
            }
        }
        keys.push_back(std::move(k));
        values.push_back(std::move(v));
        Vec out(c.width()), scores(pos + 1);
        for (int h = 0; h < c.heads; ++h) {
            int base = h / (c.heads / c.kv) * c.dim;
            for (int t = 0; t <= pos; ++t) {
                double dot = 0;
                for (int j = 0; j < c.dim; ++j) dot += q[h * c.dim + j] * keys[t][base + j];
                scores[t] = dot / std::sqrt(double(c.dim));
            }
            double peak = *std::max_element(scores.begin(), scores.end());
            double mass = 0;
            for (double& s : scores) {
                s = std::exp(s - peak);
                mass += s;
            }
            for (int t = 0; t <= pos; ++t)
                for (int j = 0; j < c.dim; ++j)
                    out[h * c.dim + j] += scores[t] / mass * values[t][base + j];
        }
        return out;
    }
};

struct Reference {
    Vec prompt, logits;
    std::vector<int> tokens;

    explicit Reference(const Engine& e) {
        auto c = e.c;
        std::vector<Cache> cache(c.layers);
        for (int t = 0; t < c.capacity(); ++t) {
            bool decode = t >= c.prompt;
            int id = decode ? tokens.back() : e.prompt[t];
            auto begin = e.embeddings.host.begin() + id * c.width();
            Vec x(begin, begin + c.width());
            for (int i = 0; i < c.layers; ++i) {
                auto& l = e.layers[i];
                Vec a = normalize(x, l.attnNorm);
                Vec attn = cache[i].attention(c, l.q.reference(a, decode),
                                             l.k.reference(a, decode), l.v.reference(a, decode));
                Vec o = l.o.reference(attn, decode);
                for (int j = 0; j < c.width(); ++j) x[j] += o[j];
                Vec b = normalize(x, l.ffnNorm);
                Vec g = l.gate.reference(b, decode), u = l.up.reference(b, decode);
                for (int j = 0; j < c.ffn; ++j) g[j] *= u[j] / (1 + std::exp(-g[j]));
                Vec down = l.down.reference(g, decode);
                for (int j = 0; j < c.width(); ++j) x[j] += down[j];
            }
            if (!decode) prompt.insert(prompt.end(), x.begin(), x.end());
            if (t >= c.prompt - 1) {
                Vec y = e.lm.reference(normalize(x, e.finalNorm), decode);
                logits.insert(logits.end(), y.begin(), y.end());
                tokens.push_back(int(std::max_element(y.begin(), y.end()) - y.begin()));
            }
        }
    }
};

template<class T>
void compare(const char* what, const T* actual, const double* expected, size_t n,
             double maxLimit, double rmsLimit) {
    double worst = 0, sum = 0;
    size_t index = 0;
    for (size_t i = 0; i < n; ++i) {
        double err = std::abs(double(actual[i]) - expected[i]);
        if (!std::isfinite(err) || err > worst) {
            worst = err;
            index = i;
            if (!std::isfinite(err)) break;
        }
        sum += err * err;
    }
    double rms = std::sqrt(sum / n);
    std::printf("  %-15s max %.6g RMS %.6g\n", what, worst, rms);
    if (!std::isfinite(worst) || worst > maxLimit || rms > rmsLimit) {
        std::fprintf(stderr, "%s[%zu] got %.9g expected %.9g\n", what, index,
                     double(actual[index]), expected[index]);
        std::exit(1);
    }
}

void verify(Format f, int dim) {
    Config c{2, 4, 2, dim, 12 * dim, 512, 65, 8};
    Engine e(c, f, true);
    Reference ref(e);
    e.capture();
    for (bool replay : {false, true}) {
        std::printf("%s %s D=%d, %d prompt + %d decode\n", name(f), replay ? "graph" : "eager",
                    c.dim, c.prompt, c.steps);
        e.prefill(c.prompt);
        e.generate(replay);
        auto x = readback(e.p.x.ptr, ref.prompt.size());
        auto y = readback(e.trace.ptr, ref.logits.size());
        auto tokens = readback(e.history.ptr + c.prompt - 1, c.steps + 1);
        compare("prompt hidden", x.data(), ref.prompt.data(), x.size(), 0.004, 0.0008);
        compare("prompt logits", y.data(), ref.logits.data(), c.vocab, 0.004, 0.0008);
        compare("decode logits", y.data() + c.vocab, ref.logits.data() + c.vocab,
                c.steps * c.vocab, 0.0006, 0.00015);
        for (int i = 0; i <= c.steps; ++i) {
            if (tokens[i] != ref.tokens[i]) {
                std::fprintf(stderr, "prediction %d got %d expected %d\n", i, tokens[i], ref.tokens[i]);
                std::exit(1);
            }
        }
        for (int pos : readback(e.positions.ptr, c.layers))
            if (pos != c.capacity()) {
                std::fprintf(stderr, "wrong cache cursor %d\n", pos);
                std::exit(1);
            }
        std::puts("  exact greedy tokens and cursors");
    }
}

template<class Setup, class Run> double medianMs(Setup setup, Run run) {
    using Clock = std::chrono::steady_clock;
    setup();
    run();
    std::array<double, 5> times;
    for (auto& ms : times) {
        setup();
        auto start = Clock::now();
        run();
        ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

void bench(int layers) {
    Config c{layers, 16, 4, 128, 5632, 8192, 2048, 16};
    std::printf("%d layers, width %d, FFN %d, H %d KV %d D %d, vocabulary %d\n",
                layers, c.width(), c.ffn, c.heads, c.kv, c.dim, c.vocab);
    for (Format f : {Q4_K, Q8_0}) {
        Engine e(c, f, false);
        e.capture();
        for (int seq : {512, 1024, 2048}) {
            if (f == Q4_K) {
                double ms = medianMs([] {}, [&] {
                    e.prefill(seq);
                    CHECK(hipStreamSynchronize(e.stream));
                });
                std::printf("FP16 prefill S=%4d   %8.2f ms   %8.1f tok/s\n", seq, ms, seq * 1000 / ms);
            } else if (seq != 1024) {
                e.prefill(seq);
            }
            if (seq == 1024) continue;
            std::vector<int> eager;
            for (bool replay : {false, true}) {
                double ms = medianMs([&] {
                    e.rewind(seq);
                    CHECK(hipStreamSynchronize(e.stream));
                }, [&] { e.generate(replay); }) / c.steps;
                auto tokens = readback(e.history.ptr + seq, c.steps);
                if (!replay) eager = tokens;
                else if (tokens != eager) {
                    std::fprintf(stderr, "graph and eager predictions differ\n");
                    std::exit(1);
                }
                std::printf("%s decode ctx=%4d %-5s %7.3f ms/tok %7.1f tok/s\n",
                            name(f), seq, replay ? "graph" : "eager", ms, 1000 / ms);
            }
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    bool benchmark = argc > 1 && !std::strcmp(argv[1], "--bench");
    int layers = 4;
    if (benchmark && argc == 4 && !std::strcmp(argv[2], "--layers")) {
        char* end;
        long n = std::strtol(argv[3], &end, 10);
        layers = !*end && n >= 1 && n <= 32 ? int(n) : 0;
    } else if (argc > 2 || (argc == 2 && !benchmark && std::strcmp(argv[1], "--verify"))) {
        layers = 0;
    }
    if (!layers) {
        std::fprintf(stderr, "usage: %s [--verify | --bench [--layers 1..32]]\n", argv[0]);
        return 2;
    }
    hipDeviceProp_t props{};
    CHECK(hipGetDeviceProperties(&props, 0));
    auto caps = aurora::coopMatrixCaps();
    std::printf("%s, FP16 cooperative matrix capability %s, subgroup %u\n", props.name,
                caps.mask & aurora::CoopMatFP16_16x16x16_F32 ? "on" : "off", caps.subgroupSize);
    if (!props.hasHalf) {
        std::fprintf(stderr, "requires shader float16 and 16-bit storage\n");
        return 77;
    }
    if (benchmark) bench(layers);
    else {
        for (int dim : {64, 128}) {
            verify(Q4_K, dim);
            verify(Q8_0, dim);
        }
        std::puts("verified");
    }
}
