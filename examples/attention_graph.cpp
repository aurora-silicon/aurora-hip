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
    CHECK(hipStreamEndCapture(stream, &graph));
    CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CHECK(hipGraphDestroy(graph));
    CHECK(miopenDestroyTensorDescriptor(desc));
    CHECK(miopenDestroy(nn));
    CHECK(hipblasDestroy(blas));
    CHECK(hipStreamDestroy(stream));

    std::vector<double> logits(keys);
    double worst = 0;
    for (int pass = 0; pass < 3; ++pass) {
        for (int i = 0; i < rows * dim; ++i)
            q[i] = ((i * 73 + pass * 7) % 113 - 56) / 32.f;
        for (int i = 0; i < heads * keys * dim; ++i)
            k[i] = ((i * 23 + pass * 13) % 97 - 48) / 32.f;
        for (int i = 0; i < heads * keys * values; ++i)
            v[i] = ((i * 11 + pass * 19) % 79 - 39) / 32.f;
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
            for (int d = 0; d < values; ++d) {
                double expected = 0;
                for (int j = 0; j < keys; ++j)
                    expected += logits[j] * v[(base + j) * values + d];
                double error = std::abs(expected / sum - out[row * values + d]);
                if (!(error < 3.e-6)) {
                    std::fprintf(stderr, "pass %d row %d feature %d error %g\n", pass, row, d,
                                 error);
                    return 1;
                }
                worst = std::max(worst, error);
            }
        }
    }
    CHECK(hipGraphExecDestroy(exec));
    for (auto p : {q, k, v, scores, out})
        CHECK(hipFree(p));
    std::printf("Attention graph 3 replays, 6 heads, max absolute error %.3g\n", worst);
}
