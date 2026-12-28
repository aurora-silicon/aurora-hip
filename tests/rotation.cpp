// FP32 plane rotations with interleaved, reversed and padded views.
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <rocblas/rocblas.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr); std::exit(1); \
} } while (false)
#define HIP(call) CHECK((call) == hipSuccess)
#define BLAS(call) CHECK((call) == HIPBLAS_STATUS_SUCCESS)
#define ROC(call) CHECK((call) == rocblas_status_success)

namespace {
void reference(std::vector<float>& data, int n, int x, int ix, int y, int iy, double c, double s) {
    if (ix < 0) x -= (n - 1) * ix;
    if (iy < 0) y -= (n - 1) * iy;
    for (int i = 0; i < n; ++i, x += ix, y += iy) {
        double a = data[x], b = data[y];
        data[x] = float(c * a + s * b);
        data[y] = float(c * b - s * a);
    }
}

void replay(hipblasHandle_t h, rocblas_handle r, hipStream_t stream, float* storage,
            int n, int x, int ix, int y, int iy) {
    float c = 0.6f, s = -0.8f;
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    BLAS(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_HOST));
    ROC(rocblas_set_pointer_mode(r, rocblas_pointer_mode_device));
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    BLAS(hipblasSrot(h, n, storage + x, ix, storage + y, iy, &c, &s));
    ROC(rocblas_srot(r, n, storage + x, ix, storage + y, iy, storage + 1, storage + 2));
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP(hipGraphDestroy(graph));
    // Host values are snapshotted. Device coefficients change between replays.
    c = s = 0;
    for (int pass = 0; pass < 2; ++pass) {
        std::vector<float> data(4096);
        for (int i = 0; i < int(data.size()); ++i) data[i] = float((i * 19 + pass * 3) % 41 - 20) / 8;
        data[1] = pass ? -0.8f : 0.f;
        data[2] = pass ? 0.6f : 1.f;
        HIP(hipMemcpy(storage, data.data(), data.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP(hipGraphLaunch(exec, stream));
        HIP(hipStreamSynchronize(stream));
        reference(data, n, x, ix, y, iy, 0.6f, -0.8f);
        reference(data, n, x, ix, y, iy, data[1], data[2]);
        std::vector<float> actual(data.size());
        HIP(hipMemcpy(actual.data(), storage, actual.size() * sizeof(float), hipMemcpyDeviceToHost));
        for (size_t i = 0; i < actual.size(); ++i)
            CHECK(std::abs(actual[i] - data[i]) <= 2e-6f);
    }
    HIP(hipGraphExecDestroy(exec));
}
} // namespace

int main() {
    hipblasHandle_t h{};
    rocblas_handle r{};
    hipStream_t stream{};
    float* storage{};
    HIP(hipStreamCreate(&stream));
    HIP(hipMalloc(&storage, 4096 * sizeof(float)));
    BLAS(hipblasCreate(&h));
    ROC(rocblas_create_handle(&r));
    BLAS(hipblasSetStream(h, stream));
    ROC(rocblas_set_stream(r, stream));
    replay(h, r, stream, storage, 521, 3, -2, 4, 2);
    replay(h, r, stream, storage, 257, 3, 4, 4, -6);
    replay(h, r, stream, storage, 129, 7, -3, 1001, -5);
    replay(h, r, stream, storage, 2, 3, 5, 4, 7);
    replay(h, r, stream, storage, 1, 3, 1, 4, -1);

#ifndef __HIP_PLATFORM_AMD__
    const float c = 1, s = 0;
    BLAS(hipblasSrot(h, 0, nullptr, 0, nullptr, 0, nullptr, nullptr));
    ROC(rocblas_srot(r, -1, nullptr, 0, nullptr, 0, nullptr, nullptr));
    CHECK(hipblasSrot(nullptr, 0, nullptr, 1, nullptr, 1, &c, &s) == HIPBLAS_STATUS_NOT_INITIALIZED);
    CHECK(rocblas_srot(nullptr, 1, storage, 1, storage + 8, 1, &c, &s) == rocblas_status_invalid_handle);
    CHECK(rocblas_srot(r, 1, storage, 0, storage + 8, 1, &c, &s) == rocblas_status_invalid_size);
    CHECK(hipblasSrot(h, 1, storage, 1, storage + 8, 0, &c, &s) == HIPBLAS_STATUS_INVALID_VALUE);
    CHECK(hipblasSrot(h, 1, storage, 1, storage + 8, 1, nullptr, &s) == HIPBLAS_STATUS_INVALID_VALUE);
    CHECK(hipblasSrot(h, 2, storage, -1, storage + 4095, 1, &c, &s) == HIPBLAS_STATUS_INVALID_VALUE);
    CHECK(hipblasSrot(h, 3, storage, 1, storage, 1, &c, &s) == HIPBLAS_STATUS_INVALID_VALUE);
    // The progressions first meet at offset 8, away from both starting addresses.
    CHECK(hipblasSrot(h, 5, storage, 4, storage + 2, -6, &c, &s) == HIPBLAS_STATUS_INVALID_VALUE);
    BLAS(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_DEVICE));
    CHECK(hipblasSrot(h, 4, storage, 2, storage + 1, 2, storage + 4, storage + 9)
          == HIPBLAS_STATUS_INVALID_VALUE);
    CHECK(rocblas_srot(r, 4, storage, 2, storage + 1, 2, &c, &s) == rocblas_status_invalid_pointer);
#endif
    // Device coefficients may live in gaps of a strided output.
    ROC(rocblas_srot(r, 4, storage, 4, storage + 1, 4, storage + 2, storage + 3));
    HIP(hipStreamSynchronize(stream));
    ROC(rocblas_destroy_handle(r));
    BLAS(hipblasDestroy(h));
    HIP(hipFree(storage));
    HIP(hipStreamDestroy(stream));
    std::puts("hipBLAS and rocBLAS plane rotation, signed strides and graph replay passed");
}
