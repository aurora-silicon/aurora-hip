#include <cublas_v2.h>
#include <cmath>
#include <cstdio>
#include <cstring>

__global__ void initialize(float* values) {
    unsigned i = threadIdx.x;
    values[i] = float(i + 1u);
}

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr); return 1; \
} } while (false)

int main() {
    cublasHandle_t handle;
    cudaStream_t stream, selected;
    CHECK(cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS);
    CHECK(cudaStreamCreate(&stream) == cudaSuccess);
    CHECK(cublasSetStream(handle, stream) == CUBLAS_STATUS_SUCCESS);
    CHECK(cublasGetStream(handle, &selected) == CUBLAS_STATUS_SUCCESS && selected == stream);
    cublasPointerMode_t mode;
    CHECK(cublasGetPointerMode(handle, &mode) == CUBLAS_STATUS_SUCCESS && mode == CUBLAS_POINTER_MODE_HOST);

    float *x, *gram;
    CHECK(cudaMalloc(&x, 6 * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&gram, 4 * sizeof(float)) == cudaSuccess);
    initialize<<<1, 6, 0, stream>>>(x);
    CHECK(cudaGetLastError() == cudaSuccess);
    constexpr float one = 1, zero = 0;
    // X has two columns [1,2,3] and [4,5,6]. Calculate the Gram matrix.
    CHECK(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, 2, 2, 3, &one, x, 3, x, 3, &zero, gram, 2)
          == CUBLAS_STATUS_SUCCESS);
    float dot;
    CHECK(cublasSdot(handle, 3, x, 1, x + 3, 1, &dot) == CUBLAS_STATUS_SUCCESS);
    CHECK(dot == 32);
    float out[4];
    CHECK(cudaMemcpy(out, gram, sizeof(out), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(out[0] == 14 && out[1] == dot && out[2] == dot && out[3] == 77);

    CHECK(cublasSdgmm(handle, CUBLAS_SIDE_RIGHT, 2, 2, gram, 2, x, 3, gram, 2)
          == CUBLAS_STATUS_SUCCESS);
    CHECK(cudaMemcpy(out, gram, sizeof(out), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(out[0] == 14 && out[1] == 32 && out[2] == 128 && out[3] == 308);

    // Apply the lower triangle of [[1,4],[2,5]] and solve it back.
    CHECK(cublasStrmm(handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N,
                      CUBLAS_DIAG_NON_UNIT, 2, 2, &one, x, 3, gram, 2, gram, 2)
          == CUBLAS_STATUS_SUCCESS);
    CHECK(cudaMemcpy(out, gram, sizeof(out), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(out[0] == 14 && out[1] == 188 && out[2] == 128 && out[3] == 1796);
    CHECK(cublasStrsm(handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N,
                      CUBLAS_DIAG_NON_UNIT, 2, 2, &one, x, 3, gram, 2)
          == CUBLAS_STATUS_SUCCESS);
    CHECK(cudaMemcpy(out, gram, sizeof(out), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(out[0] == 14 && out[1] == 32 && out[2] == 128 && out[3] == 308);

    // Read the first row backwards, preserving the other row as a guard.
    CHECK(cublasStrmv(handle, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                      2, x, 3, gram, -2) == CUBLAS_STATUS_SUCCESS);
    CHECK(cudaMemcpy(out, gram, sizeof(out), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(out[0] == 326 && out[1] == 32 && out[2] == 128 && out[3] == 308);
    CHECK(cublasStrsv(handle, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                      2, x, 3, gram, -2) == CUBLAS_STATUS_SUCCESS);
    CHECK(cudaMemcpy(out, gram, sizeof(out), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(out[0] == 14 && out[1] == 32 && out[2] == 128 && out[3] == 308);

    // The first two entries of each packed column represent [[1,0],[2,4]].
    CHECK(cublasSgbmv(handle, CUBLAS_OP_T, 2, 2, 1, 0, &one, x, 3, gram, 1,
                      &zero, gram + 2, 1) == CUBLAS_STATUS_SUCCESS);
    CHECK(cudaMemcpy(out, gram, sizeof(out), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(out[0] == 14 && out[1] == 32 && out[2] == 78 && out[3] == 128);

    // Reflect the same stored band to apply [[1,2],[2,4]].
    CHECK(cublasSsbmv(handle, CUBLAS_FILL_MODE_LOWER, 2, 1, &one, x, 3, gram, 1,
                      &zero, gram + 2, 1) == CUBLAS_STATUS_SUCCESS);
    CHECK(cudaMemcpy(out, gram, sizeof(out), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(out[0] == 14 && out[1] == 32 && out[2] == 78 && out[3] == 156);

    CHECK(cublasStbmv(handle, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                      2, 1, x, 3, gram, 1) == CUBLAS_STATUS_SUCCESS);
    CHECK(cudaMemcpy(out, gram, sizeof(out), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(out[0] == 14 && out[1] == 156);
    CHECK(cublasStbsv(handle, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                      2, 1, x, 3, gram, 1) == CUBLAS_STATUS_SUCCESS);
    CHECK(cudaMemcpy(out, gram, sizeof(out), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(out[0] == 14 && out[1] == 32);

    // Upper column-packed A = [[1,2],[0,3]]. Verify both directions.
    CHECK(cublasStpmv(handle, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                      2, x, gram, 1) == CUBLAS_STATUS_SUCCESS);
    CHECK(cudaMemcpy(out, gram, sizeof(out), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(out[0] == 78 && out[1] == 96);
    CHECK(cublasStpsv(handle, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                      2, x, gram, 1) == CUBLAS_STATUS_SUCCESS);
    CHECK(cudaMemcpy(out, gram, sizeof(out), cudaMemcpyDeviceToHost) == cudaSuccess);
    // The packed solve divides by three, which may use a GPU reciprocal.
    CHECK(std::abs(out[0] - 14) < 2.e-5f && std::abs(out[1] - 32) < 1.e-5f);
    const float original[] = {14, 32};
    CHECK(cudaMemcpy(gram, original, sizeof(original), cudaMemcpyHostToDevice) == cudaSuccess);

    // Packed [[1,2],[2,3]] times [14,32], then add the outer product.
    CHECK(cublasSspmv(handle, CUBLAS_FILL_MODE_UPPER, 2, &one, x, gram, 1,
                      &zero, gram + 2, 1) == CUBLAS_STATUS_SUCCESS);
    CHECK(cudaMemcpy(out, gram, sizeof(out), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(out[2] == 78 && out[3] == 124);
    CHECK(cublasSspr(handle, CUBLAS_FILL_MODE_UPPER, 2, &one, gram, 1, x) == CUBLAS_STATUS_SUCCESS);
    CHECK(cudaMemcpy(out, x, sizeof(out), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(out[0] == 197 && out[1] == 450 && out[2] == 1027 && out[3] == 4);

    CHECK(cublasSspr2(handle, CUBLAS_FILL_MODE_UPPER, 2, &one, gram, 1, gram + 2, 1, x)
          == CUBLAS_STATUS_SUCCESS);
    CHECK(cudaMemcpy(out, x, sizeof(out), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(out[0] == 2381 && out[1] == 4682 && out[2] == 8963 && out[3] == 4);

    // A single conjugated column dotted with two complex values.
    cuComplex column[] = {{1, 2}, {3, -1}}, vector[] = {{2, 1}, {-1, 2}};
    cuComplex z{}, unit{1, 0}, clear{0, 0};
    auto* a = reinterpret_cast<cuComplex*>(x);
    auto* b = reinterpret_cast<cuComplex*>(gram);
    CHECK(cudaMemcpy(a, column, sizeof(column), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(b, vector, sizeof(vector), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cublasCgemv(handle, CUBLAS_OP_C, 2, 1, &unit, a, 2, b, 1, &clear, a + 2, 1)
          == CUBLAS_STATUS_SUCCESS);
    CHECK(cudaMemcpy(&z, a + 2, sizeof(z), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(z.x == -1 && z.y == 2);

    // (1 + 2i) * ((2 + i) + (2 - i)) adds 4 + 8i to the prior result.
    CHECK(cublasCgeru(handle, 1, 1, &unit, a, 1, b, 1, a + 2, 1) == CUBLAS_STATUS_SUCCESS);
    CHECK(cublasCgerc(handle, 1, 1, &unit, a, 1, b, 1, a + 2, 1) == CUBLAS_STATUS_SUCCESS);
    CHECK(cudaMemcpy(&z, a + 2, sizeof(z), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(z.x == 3 && z.y == 10);
    CHECK(cublasCher(handle, CUBLAS_FILL_MODE_LOWER, 1, &one, b, 1, a + 2, 1)
          == CUBLAS_STATUS_SUCCESS);
    CHECK(cudaMemcpy(&z, a + 2, sizeof(z), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(z.x == 8 && z.y == 0);
    CHECK(cublasChemv(handle, CUBLAS_FILL_MODE_UPPER, 1, &unit, a + 2, 1, b, 1,
                      &unit, a, 1) == CUBLAS_STATUS_SUCCESS);
    CHECK(cudaMemcpy(&z, a, sizeof(z), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(z.x == 17 && z.y == 10);

    cublasStatus_t error = cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, 2, 2, 3,
                                        &one, x, 2, x, 3, &zero, gram, 2);
    CHECK(error == CUBLAS_STATUS_INVALID_VALUE);
    CHECK(std::strcmp(cublasGetStatusName(error), "CUBLAS_STATUS_INVALID_VALUE") == 0);
    CHECK(cublasDestroy(handle) == CUBLAS_STATUS_SUCCESS);
    CHECK(cudaFree(gram) == cudaSuccess);
    CHECK(cudaFree(x) == cudaSuccess);
    CHECK(cudaStreamDestroy(stream) == cudaSuccess);
    std::puts("CUDA source Gram matrix and cuBLAS error handling passed");
}
