// Diffuse multiple signals around a directed ring with one CSR product per step.
#include <hip/hip_runtime.h>
#include <hipsparse/hipsparse.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(call) do { if (auto err = (call)) { \
    std::fprintf(stderr, "%s failed with status %d\n", #call, int(err)); std::exit(1); \
} } while (false)

template<class T>
T* upload(const std::vector<T>& values) {
    T* ptr{};
    const size_t bytes = values.size() * sizeof(T);
    CHECK(hipMalloc(&ptr, bytes));
    CHECK(hipMemcpy(ptr, values.data(), bytes, hipMemcpyHostToDevice));
    return ptr;
}

int main() {
    constexpr int nodes = 257, signals = 17, steps = 15;
    std::vector<int> offsets{0}, columns;
    std::vector<float> weights, data(nodes * signals);
    for (int row = 0; row < nodes; ++row) {
        // Keep columns sorted including the two wraparound rows.
        for (int col = 0; col < nodes; ++col) {
            int distance = (col - row + nodes) % nodes;
            if (distance != 0 && distance != 1 && distance != nodes - 1) continue;
            columns.push_back(col);
            weights.push_back(distance == 0 ? 0.5f : distance == 1 ? 0.375f : 0.125f);
        }
        offsets.push_back(int(columns.size()));
        for (int i = 0; i < signals; ++i)
            data[row * signals + i] = float(std::cos(0.031 * row * (i + 1)) + (row == i));
    }
    std::vector<double> ref(data.begin(), data.end()), next(ref.size());
    int *row_ptr = upload(offsets), *col_ptr = upload(columns);
    float* values = upload(weights);
    float* buffers[2] = {upload(data), nullptr};
    const size_t bytes = data.size() * sizeof(float);
    CHECK(hipMalloc(&buffers[1], bytes));
    hipsparseHandle_t handle{};
    hipsparseSpMatDescr_t a{};
    hipsparseDnMatDescr_t x[2]{};
    CHECK(hipsparseCreate(&handle));
    CHECK(hipsparseCreateCsr(&a, nodes, nodes, columns.size(), row_ptr, col_ptr, values,
                             HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_BASE_ZERO,
                             HIP_R_32F));
    const float one = 1, zero = 0;
    const auto op = HIPSPARSE_OPERATION_NON_TRANSPOSE;
    const auto alg = HIPSPARSE_SPMM_ALG_DEFAULT;
    void* work[2]{};
    for (int i = 0; i < 2; ++i)
        CHECK(hipsparseCreateDnMat(&x[i], nodes, signals, signals, buffers[i], HIP_R_32F,
                                   HIPSPARSE_ORDER_ROW));
    for (int i = 0; i < 2; ++i) {
        size_t size{};
        CHECK(hipsparseSpMM_bufferSize(handle, op, op, &one, a, x[i], &zero, x[1-i],
                                       HIP_R_32F, alg, &size));
        if (size) CHECK(hipMalloc(&work[i], size));
        CHECK(hipsparseSpMM_preprocess(handle, op, op, &one, a, x[i], &zero, x[1-i],
                                       HIP_R_32F, alg, work[i]));
    }
    for (int step = 0; step < steps; ++step) {
        int i = step % 2;
        CHECK(hipsparseSpMM(handle, op, op, &one, a, x[i], &zero, x[1-i], HIP_R_32F, alg, work[i]));
        for (int row = 0; row < nodes; ++row) {
            for (int j = 0; j < signals; ++j) {
                next[row * signals + j] = 0.5 * ref[row * signals + j]
                    + 0.375 * ref[((row + 1) % nodes) * signals + j]
                    + 0.125 * ref[((row + nodes - 1) % nodes) * signals + j];
            }
        }
        ref.swap(next);
    }
    CHECK(hipMemcpy(data.data(), buffers[steps % 2], bytes, hipMemcpyDeviceToHost));
    for (int i = 0; i < 2; ++i) {
        CHECK(hipsparseDestroyDnMat(x[i]));
        if (work[i]) CHECK(hipFree(work[i]));
        CHECK(hipFree(buffers[i]));
    }
    CHECK(hipsparseDestroySpMat(a));
    CHECK(hipsparseDestroy(handle));
    CHECK(hipFree(row_ptr));
    CHECK(hipFree(col_ptr));
    CHECK(hipFree(values));
    double worst = 0;
    for (size_t i = 0; i < data.size(); ++i) {
        if (!std::isfinite(data[i])) return 1;
        worst = std::max(worst, std::abs(data[i] - ref[i]));
    }
    std::printf("Diffusion %d nodes, %d signals, %d steps, max error %.3g\n", nodes, signals, steps, worst);
    return worst < 2.e-6 ? 0 : 1;
}
