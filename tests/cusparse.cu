// Standalone CUDA source. Generate x with a CUDA kernel on the same stream
// as the subsequent cuSPARSE multiplication.
#include <cusparse.h>
#include <cstdio>
#include <cstring>

__global__ void fill_vector(float* x) {
    unsigned i = threadIdx.x;
    x[i] = float(i + 1u);
}

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr); return 1; \
} } while (false)
#define SPARSE(call) do { cusparseStatus_t err = (call); if (err != CUSPARSE_STATUS_SUCCESS) { \
    std::fprintf(stderr, "%s: %s (%s)\n", #call, cusparseGetErrorName(err), \
                 cusparseGetErrorString(err)); return 1; \
} } while (false)

int main() {
    constexpr int rows = 4, cols = 3, nnz = 5;
    const int offsets[] = {1, 3, 3, 4, 6};
    const int indices[] = {1, 3, 2, 1, 2};
    const float values[] = {2, -1, 5, -4, 3};
    float output[] = {2, 4, 6, 8};
    int *dr{}, *dc{};
    float *dv{}, *x{}, *y{};
    CHECK(cudaMalloc(&dr, sizeof(offsets)) == cudaSuccess);
    CHECK(cudaMalloc(&dc, sizeof(indices)) == cudaSuccess);
    CHECK(cudaMalloc(&dv, sizeof(values)) == cudaSuccess);
    CHECK(cudaMalloc(&x, cols * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&y, sizeof(output)) == cudaSuccess);
    CHECK(cudaMemcpy(dr, offsets, sizeof(offsets), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(dc, indices, sizeof(indices), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(dv, values, sizeof(values), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(y, output, sizeof(output), cudaMemcpyHostToDevice) == cudaSuccess);

    cudaStream_t stream{}, selected{};
    CHECK(cudaStreamCreate(&stream) == cudaSuccess);
    cusparseHandle_t h{};
    SPARSE(cusparseCreate(&h));
    SPARSE(cusparseSetStream(h, stream));
    SPARSE(cusparseGetStream(h, &selected));
    CHECK(selected == stream);
    SPARSE(cusparseSetPointerMode(h, CUSPARSE_POINTER_MODE_HOST));
    cusparseSpMatDescr_t mat{};
    cusparseDnVecDescr_t vx{}, vy{};
    constexpr cudaDataType type = CUDA_R_32F;
    SPARSE(cusparseCreateCsr(&mat, rows, cols, nnz, dr, dc, dv, CUSPARSE_INDEX_32I,
                              CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ONE, type));
    SPARSE(cusparseCreateDnVec(&vx, cols, x, type));
    SPARSE(cusparseCreateDnVec(&vy, rows, y, type));
    int64_t m, n, entries;
    SPARSE(cusparseSpMatGetSize(mat, &m, &n, &entries));
    CHECK(m == rows && n == cols && entries == nnz);

    const float alpha = 2, beta = -0.5f;
    constexpr cusparseOperation_t op = CUSPARSE_OPERATION_NON_TRANSPOSE;
    constexpr cusparseSpMVAlg_t alg = CUSPARSE_SPMV_ALG_DEFAULT;
    size_t bytes{};
    void* scratch{};
    SPARSE(cusparseSpMV_bufferSize(h, op, &alpha, mat, vx, &beta, vy, type, alg, &bytes));
    CHECK(cudaMalloc(&scratch, bytes) == cudaSuccess);
    SPARSE(cusparseSpMV_preprocess(h, op, &alpha, mat, vx, &beta, vy, type, alg, scratch));
    fill_vector<<<1, cols, 0, stream>>>(x);
    CHECK(cudaGetLastError() == cudaSuccess);
    SPARSE(cusparseSpMV(h, op, &alpha, mat, vx, &beta, vy, type, alg, scratch));
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
    CHECK(cudaMemcpy(output, y, sizeof(output), cudaMemcpyDeviceToHost) == cudaSuccess);
    // A x = [-1, 0, 10, 2], including the empty second row.
    const float expected[] = {-3, -2, 17, 0};
    for (int i = 0; i < rows; ++i) CHECK(output[i] == expected[i]);

    auto err = cusparseSpMV(h, op, &alpha, mat, vx, &beta, vy, CUDA_R_64F, alg, scratch);
    CHECK(err == CUSPARSE_STATUS_NOT_SUPPORTED);
    CHECK(std::strcmp(cusparseGetErrorName(err), "CUSPARSE_STATUS_NOT_SUPPORTED") == 0);
    // The CUDA aliases should accept a zero-width result without storage.
    cusparseDnMatDescr_t emptyB{}, emptyC{};
    SPARSE(cusparseCreateDnMat(&emptyB, cols, 0, 0, nullptr, CUDA_R_32F, CUSPARSE_ORDER_ROW));
    SPARSE(cusparseCreateDnMat(&emptyC, rows, 0, rows, nullptr, CUDA_R_32F, CUSPARSE_ORDER_COL));
    bytes = 42;
    SPARSE(cusparseSpMM_bufferSize(h, op, op, &alpha, mat, emptyB, &beta, emptyC, CUDA_R_32F,
                               CUSPARSE_SPMM_ALG_DEFAULT, &bytes));
    CHECK(bytes == 0);
    SPARSE(cusparseSpMM(h, op, op, &alpha, mat, emptyB, &beta, emptyC, CUDA_R_32F,
                    CUSPARSE_SPMM_ALG_DEFAULT, nullptr));
    SPARSE(cusparseDestroyDnMat(emptyB));
    SPARSE(cusparseDestroyDnMat(emptyC));
    SPARSE(cusparseDestroySpMat(mat));
    SPARSE(cusparseDestroyDnVec(vx));
    SPARSE(cusparseDestroyDnVec(vy));
    SPARSE(cusparseDestroy(h));
    CHECK(cudaStreamDestroy(stream) == cudaSuccess);
    CHECK(cudaFree(scratch) == cudaSuccess);
    CHECK(cudaFree(dr) == cudaSuccess);
    CHECK(cudaFree(dc) == cudaSuccess);
    CHECK(cudaFree(dv) == cudaSuccess);
    CHECK(cudaFree(x) == cudaSuccess);
    CHECK(cudaFree(y) == cudaSuccess);
    std::puts("cuSPARSE one-based CSR, stream ordering and error handling passed");
}
