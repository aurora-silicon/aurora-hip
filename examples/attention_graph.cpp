// Graph-captured cross attention over a batch of independent heads.
// Unlike the tiled example, this path materializes scores and is useful
// for testing library composition, parameter capture and allocation lifetime.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <hipblas/hipblas.h>
#include <miopen/miopen.h>
#include <vector>

#define CHECK(call)                                                                                \
    do {                                                                                           \
        auto e = (call);                                                                           \
        if (e) {                                                                                   \
            std::fprintf(stderr, "%s returned %d\n", #call, int(e));                               \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int main() {
    constexpr int heads = 6, queries = 17, keys = 137, dim = 31, values = 23;
    constexpr int rows = heads * queries;
    float *q, *k, *v, *out, *scores;
    CHECK(hipMallocManaged(&q, rows * dim * sizeof(float)));
    CHECK(hipMallocManaged(&k, heads * keys * dim * sizeof(float)));
    CHECK(hipMallocManaged(&v, heads * keys * values * sizeof(float)));
    CHECK(hipMallocManaged(&out, rows * values * sizeof(float)));
    CHECK(hipMalloc(&scores, rows * keys * sizeof(float)));
    float *dq, *dk, *dv, *dy, *ds;
    CHECK(hipMallocManaged(&dq, rows * dim * sizeof(float)));
    CHECK(hipMallocManaged(&dk, heads * keys * dim * sizeof(float)));
    CHECK(hipMallocManaged(&dv, heads * keys * values * sizeof(float)));
    CHECK(hipMallocManaged(&dy, rows * values * sizeof(float)));
    CHECK(hipMalloc(&ds, rows * keys * sizeof(float)));
    hipStream_t stream;
    hipblasHandle_t blas;
    miopenHandle_t nn;
    miopenTensorDescriptor_t desc;
    CHECK(hipStreamCreate(&stream));
    CHECK(hipblasCreate(&blas));
    CHECK(hipblasSetStream(blas, stream));
    CHECK(miopenCreateWithStream(&nn, stream));
    CHECK(miopenCreateTensorDescriptor(&desc));
    CHECK(miopenSet4dTensorDescriptor(desc, miopenFloat, rows, keys, 1, 1));

    // Row-major Q K^T appears as K Q^T in the column-major BLAS interface.
    const float scale = 1.f / std::sqrt(float(dim)), one = 1, zero = 0;
    hipGraph_t graph;
    hipGraphExec_t exec;
    CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    CHECK(hipblasSgemmStridedBatched(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, keys, queries, dim, &scale,
                                     k, dim, keys * dim, q, dim, queries * dim, &zero, scores, keys,
                                     queries * keys, heads));
    CHECK(miopenSoftmaxForward_V2(nn, &one, desc, scores, &zero, desc, scores,
                                  MIOPEN_SOFTMAX_ACCURATE, MIOPEN_SOFTMAX_MODE_INSTANCE));
    CHECK(hipblasSgemmStridedBatched(blas, HIPBLAS_OP_N, HIPBLAS_OP_N, values, queries, keys, &one,
                                     v, values, keys * values, scores, keys, queries * keys, &zero,
                                     out, values, queries * values, heads));
    // V and the normalized probabilities each receive a gradient. Reuse
    // the latter buffer for the softmax derivative before computing dQ, dK.
    CHECK(hipblasSgemmStridedBatched(blas, HIPBLAS_OP_N, HIPBLAS_OP_T, values, keys, queries, &one,
                                     dy, values, queries * values, scores, keys, queries * keys,
                                     &zero, dv, values, keys * values, heads));
    CHECK(hipblasSgemmStridedBatched(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, keys, queries, values, &one,
                                     v, values, keys * values, dy, values, queries * values,
                                     &zero, ds, keys, queries * keys, heads));
    CHECK(miopenSoftmaxBackward_V2(nn, &one, desc, scores, desc, ds, &zero, desc, ds,
                                   MIOPEN_SOFTMAX_ACCURATE, MIOPEN_SOFTMAX_MODE_INSTANCE));
    CHECK(hipblasSgemmStridedBatched(blas, HIPBLAS_OP_N, HIPBLAS_OP_N, dim, queries, keys, &scale,
                                     k, dim, keys * dim, ds, keys, queries * keys, &zero, dq,
                                     dim, queries * dim, heads));
    CHECK(hipblasSgemmStridedBatched(blas, HIPBLAS_OP_N, HIPBLAS_OP_T, dim, keys, queries, &scale,
                                     q, dim, queries * dim, ds, keys, queries * keys, &zero, dk,
                                     dim, keys * dim, heads));
    CHECK(hipStreamEndCapture(stream, &graph));
    CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CHECK(hipGraphDestroy(graph));
    std::vector<double> logits(keys);
    double worst = 0, worst_grad = 0;
    for (int pass = 0; pass < 3; ++pass) {
        for (int i = 0; i < rows * dim; ++i)
            q[i] = ((i * 73 + pass * 7) % 113 - 56) / 32.f;
        for (int i = 0; i < heads * keys * dim; ++i)
            k[i] = ((i * 23 + pass * 13) % 97 - 48) / 32.f;
        for (int i = 0; i < heads * keys * values; ++i)
            v[i] = ((i * 11 + pass * 19) % 79 - 39) / 32.f;
        for (int i = 0; i < rows * values; ++i)
            dy[i] = ((i * 29 + pass * 11) % 67 - 33) / 32.f;
        std::vector<double> ref_q(rows * dim), ref_k(heads * keys * dim),
                            ref_v(heads * keys * values);
        std::fill_n(dq, ref_q.size(), NAN);
        std::fill_n(dk, ref_k.size(), NAN);
        std::fill_n(dv, ref_v.size(), NAN);
        std::fill_n(out, rows * values, NAN);
        CHECK(hipGraphLaunch(exec, nullptr));
        CHECK(hipDeviceSynchronize());
        for (int row = 0; row < rows; ++row) {
            const int base = (row / queries) * keys;
            for (int j = 0; j < keys; ++j) {
                double dot = 0;
                for (int d = 0; d < dim; ++d)
                    dot += double(q[row * dim + d]) * k[(base + j) * dim + d];
                logits[j] = dot / std::sqrt(double(dim));
            }
            const double largest = *std::max_element(logits.begin(), logits.end());
            double sum = 0;
            for (auto& score : logits) {
                score = std::exp(score - largest);
                sum += score;
            }
            // Differentiate each output directly. The derivative of
            // output[d] w.r.t. logit[j] is p[j] * (v[j,d] - output[d]).
            std::vector<double> dscore(keys);
            for (int d = 0; d < values; ++d) {
                double expected = 0;
                for (int j = 0; j < keys; ++j)
                    expected += logits[j] * v[(base + j) * values + d];
                expected /= sum;
                for (int j = 0; j < keys; ++j) {
                    int index = (base + j) * values + d;
                    double weighted = dy[row * values + d] * logits[j] / sum;
                    ref_v[index] += weighted;
                    dscore[j] += weighted * (v[index] - expected);
                }
                double error = std::abs(expected - out[row * values + d]);
                if (!(error < 3.e-6)) {
                    std::fprintf(stderr, "pass %d row %d feature %d error %g\n", pass, row, d,
                                 error);
                    return 1;
                }
                worst = std::max(worst, error);
            }
            for (int j = 0; j < keys; ++j) {
                double grad = dscore[j] / std::sqrt(double(dim));
                for (int d = 0; d < dim; ++d) {
                    int qi = row * dim + d, ki = (base + j) * dim + d;
                    ref_q[qi] += grad * k[ki];
                    ref_k[ki] += grad * q[qi];
                }
            }
        }
        auto matches = [&](const char* name, const float* got, const std::vector<double>& ref) {
            for (size_t i = 0; i < ref.size(); ++i) {
                double error = std::abs(got[i] - ref[i]);
                if (!(error < 3.e-6)) {
                    std::fprintf(stderr, "pass %d %s[%zu] error %g\n", pass, name, i, error);
                    return false;
                }
                worst_grad = std::max(worst_grad, error);
            }
            return true;
        };
        if (!matches("dQ", dq, ref_q) || !matches("dK", dk, ref_k) || !matches("dV", dv, ref_v))
            return 1;
    }
    CHECK(hipGraphExecDestroy(exec));
    // Other HIP libraries may retain handle-owned workspace in graph
    // nodes. Keep all resources alive through the final replay.
    CHECK(miopenDestroyTensorDescriptor(desc));
    CHECK(miopenDestroy(nn));
    CHECK(hipblasDestroy(blas));
    CHECK(hipStreamDestroy(stream));

    for (auto p : {q, k, v, scores, out, dq, dk, dv, dy, ds})
        CHECK(hipFree(p));
    std::printf("Attention graph 3 replays, 6 heads, max absolute error %.3g, gradients %.3g\n",
                worst, worst_grad);
}
