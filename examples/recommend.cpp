// Score only the requested user-item pairs. The CSR pattern is the candidate list.
#include "device_buffer.hpp"
#include <hipsparse/hipsparse.h>
#include <algorithm>
#include <cmath>

int main() {
    constexpr int users = 193, items = 521, features = 37;
    std::vector<int> offsets{0}, columns;
    std::vector<float> scores, left(users * features), right(items * features);
    for (int i = 0; i < users * features; ++i) left[i] = float(i*7%43 - 21) / 32;
    for (int i = 0; i < items * features; ++i) right[i] = float(i*31%53 - 26) / 32;
    for (int i = 0; i < users; ++i) {
        for (int j = 0; j < items; ++j) {
            if (i % 19 == 0 || (i*17 + j*13) % 23 > 1) continue;
            columns.push_back(j);
            scores.push_back(float((i + j) % 7) / 8);
        }
        offsets.push_back(int(columns.size()));
    }
    Buffer<int> row(offsets), col(columns);
    Buffer<float> x(left), y(right), z(scores);
    hipsparseHandle_t h{};
    hipsparseDnMatDescr_t a{}, b{};
    hipsparseSpMatDescr_t c{};
    CHECK(hipsparseCreate(&h));
    CHECK(hipsparseCreateDnMat(&a, users, features, features, x.ptr, HIP_R_32F, HIPSPARSE_ORDER_ROW));
    CHECK(hipsparseCreateDnMat(&b, items, features, features, y.ptr, HIP_R_32F, HIPSPARSE_ORDER_ROW));
    CHECK(hipsparseCreateCsr(&c, users, items, scores.size(), row.ptr, col.ptr, z.ptr,
        HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_BASE_ZERO, HIP_R_32F));
    constexpr auto n = HIPSPARSE_OPERATION_NON_TRANSPOSE, t = HIPSPARSE_OPERATION_TRANSPOSE;
    constexpr auto alg = HIPSPARSE_SDDMM_ALG_DEFAULT;
    const float alpha = .5f, beta = -.25f;
    size_t bytes = 0;
    CHECK(hipsparseSDDMM_bufferSize(h, n, t, &alpha, a, b, &beta, c, HIP_R_32F, alg, &bytes));
    Buffer<unsigned char> scratch(bytes);
    CHECK(hipsparseSDDMM_preprocess(h, n, t, &alpha, a, b, &beta, c, HIP_R_32F, alg, scratch.ptr));
    CHECK(hipsparseSDDMM(h, n, t, &alpha, a, b, &beta, c, HIP_R_32F, alg, scratch.ptr));
    std::vector<float> actual(scores.size());
    CHECK(hipMemcpy(actual.data(), z.ptr, actual.size()*sizeof(float), hipMemcpyDeviceToHost));
    CHECK(hipsparseDestroySpMat(c));
    CHECK(hipsparseDestroyDnMat(b));
    CHECK(hipsparseDestroyDnMat(a));
    CHECK(hipsparseDestroy(h));
    for (int i = 0; i < users; ++i) {
        for (int p = offsets[i]; p < offsets[i+1]; ++p) {
            double sum = 0;
            for (int k = 0; k < features; ++k)
                sum += double(left[i*features+k]) * right[columns[p]*features+k];
            if (actual[p] != alpha * sum + beta * scores[p]) {
                std::fprintf(stderr, "score %d: got %.9g expected %.9g\n",
                             p, actual[p], alpha * sum + beta * scores[p]);
                return 1;
            }
        }
    }
    std::printf("Sampled recommendation scores matched all %zu candidate pairs\n", scores.size());
}
