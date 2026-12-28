// Exercise CUDA enum translation together with a captured user kernel.
#include <cusolverDn.h>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr); std::exit(1); \
} } while (false)
#define CUDA(call) CHECK((call) == cudaSuccess)
#define SOLVER(call) CHECK((call) == CUSOLVER_STATUS_SUCCESS)

__global__ void double_rhs(float* b) {
    unsigned i = threadIdx.x;
    b[i] *= 2.0f;
}

int main() {
    cudaStream_t stream{}, selected{};
    cusolverDnHandle_t handle{};
    CUDA(cudaStreamCreate(&stream));
    SOLVER(cusolverDnCreate(&handle));
    SOLVER(cusolverDnSetStream(handle, stream));
    SOLVER(cusolverDnGetStream(handle, &selected));
    CHECK(selected == stream);
    float *a{}, *b{};
    int *pivots{}, *info{};
    CUDA(cudaMalloc(&a, 9 * sizeof(float)));
    CUDA(cudaMalloc(&b, 6 * sizeof(float)));
    CUDA(cudaMalloc(&pivots, 3 * sizeof(int)));
    CUDA(cudaMalloc(&info, 2 * sizeof(int)));
    int work = -1;
    CHECK(cusolverDnSpotrf_bufferSize(handle, CUBLAS_FILL_MODE_FULL, 2, a, 2, &work)
          == CUSOLVER_STATUS_INVALID_VALUE);
    CHECK(cusolverDnSgetrf_bufferSize(handle, 257, 2, a, 257, &work) == CUSOLVER_STATUS_SUCCESS &&
          work >= 0);
    CHECK(cusolverDnSgetrf_bufferSize(nullptr, 2, 2, a, 2, &work) == CUSOLVER_STATUS_NOT_INITIALIZED);

    int result[2]{};
    for (auto fill : {CUBLAS_FILL_MODE_LOWER, CUBLAS_FILL_MODE_UPPER}) {
        // A = [[4, 2], [2, 5]]. The other triangle contains a sentinel.
        const bool lower = fill == CUBLAS_FILL_MODE_LOWER;
        const float matrix[] = {4, lower ? 2.f : -91.f, lower ? -91.f : 2.f, 5};
        const float rhs[] = {10, 17, 6, -1};
        CUDA(cudaMemcpy(a, matrix, sizeof(matrix), cudaMemcpyHostToDevice));
        CUDA(cudaMemcpy(b, rhs, sizeof(rhs), cudaMemcpyHostToDevice));
        CUDA(cudaMemset(info, 0xff, sizeof(result)));
        SOLVER(cusolverDnSpotrf_bufferSize(handle, fill, 2, a, 2, &work));
        CHECK(work == 0);
        SOLVER(cusolverDnSpotrf(handle, fill, 2, a, 2, nullptr, work, info));
        SOLVER(cusolverDnSpotrs(handle, fill, 2, 2, a, 2, b, 2, info + 1));
        CUDA(cudaStreamSynchronize(stream));
        float factor[4], x[4];
        CUDA(cudaMemcpy(factor, a, sizeof(factor), cudaMemcpyDeviceToHost));
        CUDA(cudaMemcpy(x, b, sizeof(x), cudaMemcpyDeviceToHost));
        CUDA(cudaMemcpy(result, info, sizeof(result), cudaMemcpyDeviceToHost));
        CHECK(result[0] == 0 && result[1] == 0);
        CHECK(factor[0] == 2 && factor[3] == 2 && factor[lower ? 1 : 2] == 1);
        CHECK(factor[lower ? 2 : 1] == -91);
        CHECK(x[0] == 1 && x[1] == 3 && x[2] == 2 && x[3] == -1);
    }

    // The two swaps form a 3-cycle. P and its inverse have different effects.
    const float matrix[] = {0, 0, -1, 2, 0, 0, 0, 4, 0};
    const float expected[] = {1, 3, -2, -4, 2, 5};
    SOLVER(cusolverDnSgetrf_bufferSize(handle, 3, 3, a, 3, &work));
    CHECK(work == 0);
    for (auto op : {CUBLAS_OP_N, CUBLAS_OP_T, CUBLAS_OP_C}) {
        cudaGraph_t graph{};
        cudaGraphExec_t exec{};
        CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        SOLVER(cusolverDnSgetrf(handle, 3, 3, a, 3, nullptr, pivots, info));
        double_rhs<<<1, 6, 0, stream>>>(b);
        CUDA(cudaGetLastError());
        SOLVER(cusolverDnSgetrs(handle, op, 3, 2, a, 3, pivots, b, 3, info + 1));
        CUDA(cudaStreamEndCapture(stream, &graph));
        CUDA(cudaGraphDebugDotPrint(graph, "/dev/null", cudaGraphDebugDotFlagsKernelNodeParams));
        CUDA(cudaGraphInstantiate(&exec, graph, 0));
        CUDA(cudaGraphDestroy(graph));
        for (int pass = 1; pass <= 2; ++pass) {
            float rhs[6]{};
            for (int col = 0; col < 2; ++col)
                for (int i = 0; i < 3; ++i)
                    for (int j = 0; j < 3; ++j)
                        rhs[i + col * 3] += matrix[op == CUBLAS_OP_N ? i + 3 * j : j + 3 * i]
                                          * expected[j + 3 * col] * pass;
            CUDA(cudaMemcpy(a, matrix, sizeof(matrix), cudaMemcpyHostToDevice));
            CUDA(cudaMemcpy(b, rhs, sizeof(rhs), cudaMemcpyHostToDevice));
            CUDA(cudaMemset(info, 0xff, sizeof(result)));
            CUDA(cudaGraphLaunch(exec, stream));
            CUDA(cudaStreamSynchronize(stream));
            float x[6];
            int swaps[3];
            CUDA(cudaMemcpy(x, b, sizeof(x), cudaMemcpyDeviceToHost));
            CUDA(cudaMemcpy(swaps, pivots, sizeof(swaps), cudaMemcpyDeviceToHost));
            CUDA(cudaMemcpy(result, info, sizeof(result), cudaMemcpyDeviceToHost));
            CHECK(result[0] == 0 && result[1] == 0);
            CHECK(swaps[0] == 3 && swaps[1] == 3 && swaps[2] == 3);
            for (int i = 0; i < 6; ++i) CHECK(x[i] == 2 * pass * expected[i]);
        }
        CUDA(cudaGraphExecDestroy(exec));
    }
    float tall[] = {3, 4, 0, 0, 0, 2};
    CUDA(cudaMemcpy(a, tall, sizeof(tall), cudaMemcpyHostToDevice));
    SOLVER(cusolverDnSgeqrf_bufferSize(handle, 3, 2, a, 3, &work));
    CHECK(work == 0);
    SOLVER(cusolverDnSgeqrf(handle, 3, 2, a, 3, b, nullptr, work, info));
    SOLVER(cusolverDnSorgqr_bufferSize(handle, 3, 2, 2, a, 3, b, &work));
    CHECK(work == 0);
    SOLVER(cusolverDnSorgqr(handle, 3, 2, 2, a, 3, b, nullptr, work, info + 1));
    CUDA(cudaStreamSynchronize(stream));
    CUDA(cudaMemcpy(result, info, sizeof(result), cudaMemcpyDeviceToHost));
    CHECK(result[0] == 0 && result[1] == 0);
    CUDA(cudaMemcpy(tall, a, sizeof(tall), cudaMemcpyDeviceToHost));
    const float expected_q[] = {-0.6f, -0.8f, 0, 0, 0, -1};
    for (int i = 0; i < 6; ++i) {
        float delta = tall[i] - expected_q[i];
        CHECK(delta > -1e-6f && delta < 1e-6f);
    }
    SOLVER(cusolverDnDestroy(handle));
    CUDA(cudaFree(info));
    CUDA(cudaFree(pivots));
    CUDA(cudaFree(b));
    CUDA(cudaFree(a));
    CUDA(cudaStreamDestroy(stream));
    std::puts("CUDA source cuSOLVER Cholesky, QR, pivoted LU and graph replay checks passed");
}
