// Check the full allocation: only the selected triangle may change. Use
// exactly representable inputs so the direct CPU product is an exact oracle.
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#if __has_include(<cublas_v2.h>) && !defined(__HIP_PLATFORM_AMD__)
#include <cublas_v2.h>
#define CHECK_CUBLAS_ALIAS 1
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr);                         \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (false)
#define OK(call) CHECK((call) == HIPBLAS_STATUS_SUCCESS)

namespace {
constexpr auto upper = HIPBLAS_FILL_MODE_UPPER;
constexpr auto lower = HIPBLAS_FILL_MODE_LOWER;
constexpr auto normal = HIPBLAS_OP_N;
constexpr float poison = std::numeric_limits<float>::quiet_NaN();
constexpr float guard = -655.25f;

struct Buffer {
    float* ptr{};
    explicit Buffer(size_t n) { CHECK(hipMallocManaged(&ptr, n * sizeof(float)) == hipSuccess); }
    ~Buffer() { CHECK(hipFree(ptr) == hipSuccess); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

void product(hipblasHandle_t h, hipStream_t stream, hipblasFillMode_t triangle,
             hipblasOperation_t op, bool batched, bool device, int n = 19, int k = 11,
             bool zeroBeta = false) {
    const int ldc = n + 3;
    const bool aligned = n % 64 == 0 && k % 16 == 0;
    const int offset = aligned ? 4 : 1;
    const bool transpose = op != normal;
    const int lda = (transpose ? k : n) + (aligned ? 4 : 2);
    const int batches = batched ? 3 : 1;
    const int span = lda * (transpose ? n : k);
    const int sa = batched && transpose ? 0 : span + 5;
    const int sc = ldc * n + 7;
    std::vector<float> a(offset + span + (batches - 1) * sa + 1, guard);
    std::vector<float> expected(3 + sc * batches, guard);
    Buffer input(a.size()), output(expected.size()), scalars(3);
    const float alpha = -0.75f, beta = (device || zeroBeta) ? 0 : 0.375f;
    scalars.ptr[1] = alpha;
    scalars.ptr[2] = beta;
    auto matrix = [sa](int batch, int row, int p) {
        return ((5 * row + 3 * p + (sa ? 7 * batch : 0)) % 17 - 8) / 8.0;
    };
    std::fill_n(output.ptr, expected.size(), guard);
    for (int b = 0; b < batches; ++b) {
        for (int row = 0; row < n; ++row)
            for (int p = 0; p < k; ++p)
                a[offset + b * sa + (transpose ? p + row * lda : row + p * lda)] =
                    float(matrix(b, row, p));
        double dots[17][17]{};
        for (int i = 0; i < 17; ++i)
            for (int j = 0; j < 17; ++j)
                for (int p = 0; p < k; ++p)
                    dots[i][j] += matrix(b, i, p) * matrix(b, j, p);
        for (int col = 0; col < n; ++col)
            for (int row = 0; row < n; ++row) {
                const int pos = 3 + b * sc + row + col * ldc;
                const float old = (2 * row - col + b) / 4.0f;
                output.ptr[pos] = old;
                expected[pos] = old;
                if (triangle == upper ? row > col : row < col)
                    continue;
                if (beta == 0)
                    output.ptr[pos] = poison;
                double sum = dots[row % 17][col % 17];
                expected[pos] = float(alpha * sum + beta * old);
            }
    }
    std::copy(a.begin(), a.end(), input.ptr);
    OK(hipblasSetPointerMode(h, device ? HIPBLAS_POINTER_MODE_DEVICE : HIPBLAS_POINTER_MODE_HOST));
    const float* x = device ? scalars.ptr + 1 : &alpha;
    const float* y = device ? scalars.ptr + 2 : &beta;
    const bool capture = n >= 128;
    if (capture) CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal) == hipSuccess);
    if (batched)
        OK(hipblasSsyrkStridedBatched(h, triangle, op, n, k, x, input.ptr + offset, lda, sa, y,
                                      output.ptr + 3, ldc, sc, batches));
    else
        OK(hipblasSsyrk(h, triangle, op, n, k, x, input.ptr + offset, lda, y, output.ptr + 3, ldc));
    hipGraphExec_t exec{};
    if (capture) {
        hipGraph_t graph{};
        CHECK(hipStreamEndCapture(stream, &graph) == hipSuccess);
        CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess);
        CHECK(hipGraphDestroy(graph) == hipSuccess);
        CHECK(hipGraphLaunch(exec, stream) == hipSuccess);
    }
    CHECK(hipStreamSynchronize(stream) == hipSuccess);
    if (capture) CHECK(hipGraphExecDestroy(exec) == hipSuccess);
    CHECK(std::equal(a.begin(), a.end(), input.ptr));
    CHECK(std::equal(expected.begin(), expected.end(), output.ptr));
}

void replay(hipblasHandle_t h, hipStream_t stream, bool device) {
    // Two output matrices share a single 2x1 input. Mutate both device
    // coefficients and matrix data after capture, including a zero product.
    Buffer storage(20);
    float* a = storage.ptr;
    float* c = a + 3;
    float* factors = a + 17;
    float hostA = 2, hostC = -1;
    OK(hipblasSetPointerMode(h, device ? HIPBLAS_POINTER_MODE_DEVICE : HIPBLAS_POINTER_MODE_HOST));
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal) == hipSuccess);
    OK(hipblasSsyrkStridedBatched(h, lower, normal, 2, 1, device ? factors : &hostA, a, 2, 0,
                                  device ? factors + 1 : &hostC, c, 3, 7, 2));
    CHECK(hipStreamEndCapture(stream, &graph) == hipSuccess);
    CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess);
    CHECK(hipGraphDestroy(graph) == hipSuccess);
    hostA = hostC = 99;
    for (int pass = 0; pass < 3; ++pass) {
        const float alpha = device ? float(pass) : 2.0f;
        const float beta = device ? float(pass - 1) : -1.0f;
        factors[0] = alpha;
        factors[1] = beta;
        a[0] = alpha ? float(pass + 2) : poison;
        a[1] = alpha ? -3.0f : poison;
        std::fill_n(c, 14, guard);
        for (int b = 0; b < 2; ++b) {
            c[b * 7] = beta ? 2.0f + b : poison;
            c[b * 7 + 1] = beta ? -1.0f : poison;
            c[b * 7 + 4] = beta ? 5.0f : poison;
        }
        CHECK(hipGraphLaunch(exec, stream) == hipSuccess);
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        for (int b = 0; b < 2; ++b) {
            const float* out = c + b * 7;
            const float r = float(pass + 2);
            CHECK(out[0] == alpha * r * r + beta * (2 + b));
            CHECK(out[1] == alpha * r * (-3) - beta);
            CHECK(out[4] == alpha * 9 + beta * 5);
            CHECK(out[2] == guard && out[3] == guard && out[5] == guard && out[6] == guard);
        }
    }
    CHECK(hipGraphExecDestroy(exec) == hipSuccess);
}

void validation(hipblasHandle_t h, hipStream_t stream) {
    constexpr auto invalid = HIPBLAS_STATUS_INVALID_VALUE;
    Buffer a(8), c(10);
    float one = 1, zero = 0, two = 2;
    OK(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_HOST));
    OK(hipblasSsyrk(h, lower, normal, 0, 3, nullptr, nullptr, 1, nullptr, nullptr, 1));
    OK(hipblasSsyrkStridedBatched(h, lower, normal, 3, 2, nullptr, nullptr, 3, 0, nullptr, nullptr,
                                  3, 0, 0));
    CHECK(hipblasSsyrk(nullptr, upper, normal, 2, 2, &one, a.ptr, 2, &one, c.ptr, 2) ==
          HIPBLAS_STATUS_NOT_INITIALIZED);
    CHECK(hipblasSsyrk(h, HIPBLAS_FILL_MODE_FULL, normal, 2, 2, &one, a.ptr, 2, &one, c.ptr, 2) ==
          HIPBLAS_STATUS_INVALID_ENUM);
    CHECK(hipblasSsyrk(h, upper, normal, 2, 2, &one, a.ptr, 1, &one, c.ptr, 2) == invalid);
    CHECK(hipblasSsyrk(h, upper, HIPBLAS_OP_T, 2, 3, &one, a.ptr, 2, &one, c.ptr, 2) == invalid);
    CHECK(hipblasSsyrk(h, upper, normal, 2, 2, &one, a.ptr, 2, &one, c.ptr, 1) == invalid);
    CHECK(hipblasSsyrk(h, upper, normal, 2, 2, &one, a.ptr, 2, &one, a.ptr + 1, 2) == invalid);
    CHECK(hipblasSsyrk(h, upper, normal, 2, 2, &one, a.ptr, 2, &one, c.ptr + 7, 2) == invalid);
    CHECK(hipblasSsyrk(h, upper, normal, 2, 2, nullptr, a.ptr, 2, &one, c.ptr, 2) == invalid);
    CHECK(hipblasSsyrkStridedBatched(h, upper, normal, 2, 2, &one, a.ptr, 2, 4, &one, c.ptr, 2, 3,
                                     2) == invalid);
    CHECK(hipblasSsyrkStridedBatched(h, upper, normal, 2, 2, &one, a.ptr, 2, 5, &one, c.ptr, 2, 4,
                                     2) == invalid);
    std::fill_n(c.ptr, 10, 3.0f);
    OK(hipblasSsyrk(h, upper, normal, 2, 0, nullptr, nullptr, 2, &two, c.ptr, 2));
    OK(hipblasSsyrk(h, lower, normal, 2, 1, &zero, nullptr, 2, &zero, c.ptr + 4, 2));
    CHECK(hipStreamSynchronize(stream) == hipSuccess);
    CHECK(c.ptr[0] == 6 && c.ptr[1] == 3 && c.ptr[2] == 6 && c.ptr[3] == 6);
    CHECK(c.ptr[4] == 0 && c.ptr[5] == 0 && c.ptr[6] == 3 && c.ptr[7] == 0);
    OK(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_DEVICE));
    a.ptr[0] = 0;
    a.ptr[1] = 2;
    OK(hipblasSsyrk(h, lower, normal, 2, 1, a.ptr, nullptr, 2, a.ptr + 1, c.ptr, 2));
    CHECK(hipStreamSynchronize(stream) == hipSuccess);
    CHECK(c.ptr[0] == 12 && c.ptr[1] == 6 && c.ptr[2] == 6 && c.ptr[3] == 12);
    CHECK(hipblasSsyrk(h, upper, normal, 2, 1, a.ptr + 1, nullptr, 2, a.ptr, c.ptr, 2) == invalid);
    OK(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_HOST));
#ifdef CHECK_CUBLAS_ALIAS
    a.ptr[0] = 3;
    a.ptr[1] = -2;
    CHECK(cublasSsyrk(h, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T, 2, 1, &one, a.ptr, 1, &zero, c.ptr,
                      2) == CUBLAS_STATUS_SUCCESS);
    CHECK(hipStreamSynchronize(stream) == hipSuccess);
    CHECK(c.ptr[0] == 9 && c.ptr[1] == 6 && c.ptr[2] == -6 && c.ptr[3] == 4);
#endif
}
} // namespace

int main() {
    hipblasHandle_t h{};
    hipStream_t stream{};
    OK(hipblasCreate(&h));
    product(h, nullptr, upper, normal, false, false);
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    OK(hipblasSetStream(h, stream));
    for (auto fill : {upper, lower})
        for (auto op : {normal, HIPBLAS_OP_T, HIPBLAS_OP_C})
            for (bool batched : {false, true})
                for (bool device : {false, true})
                    product(h, stream, fill, op, batched, device);
    for (auto fill : {upper, lower})
        for (auto op : {normal, HIPBLAS_OP_T}) {
            for (int size : {128, 192, 257, 512, 1024})
                for (bool zero : {true, false})
                    product(h, stream, fill, op, false, false, size, size, zero);
            product(h, stream, fill, op, false, false, 512, 93, true);
            product(h, stream, fill, op, false, true, 257, 93);
        }
    replay(h, stream, false);
    replay(h, stream, true);
    validation(h, stream);
    OK(hipblasDestroy(h));
    CHECK(hipStreamDestroy(stream) == hipSuccess);
    std::puts("FP32 symmetric rank-k updates and graph replay matched CPU products");
}
