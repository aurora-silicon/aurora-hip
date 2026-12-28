// Exercise the rocBLAS handle shared by the rocSOLVER source adapter and
// BLAS calls. The first private status word is allocated inside capture.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <rocsolver/rocsolver.h>
#include <vector>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr);                         \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (false)
#define OK(call) CHECK((call) == rocblas_status_success)
#define HIP(call) CHECK((call) == hipSuccess)

namespace {
template <class T> struct Buffer {
    T* ptr{};
    size_t count;
    explicit Buffer(size_t n) : count(n) { HIP(hipMalloc(&ptr, n * sizeof(T))); }
    void write(const std::vector<T>& data) {
        CHECK(data.size() == count);
        HIP(hipMemcpy(ptr, data.data(), count * sizeof(T), hipMemcpyHostToDevice));
    }
    std::vector<T> read() const {
        std::vector<T> out(count);
        HIP(hipMemcpy(out.data(), ptr, count * sizeof(T), hipMemcpyDeviceToHost));
        return out;
    }
    ~Buffer() { HIP(hipFree(ptr)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

void replay(rocblas_handle h, hipStream_t stream) {
    Buffer<float> a(4), b(4), out(4), lu(9), rhs(3), q(4), tau(1);
    Buffer<int> info(2), pivots(3);
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    OK(rocblas_set_pointer_mode(h, rocblas_pointer_mode_device));
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    OK(rocsolver_spotrf(h, rocblas_fill_upper, 2, a.ptr, 2, info.ptr));
    OK(rocsolver_spotrs(h, rocblas_fill_upper, 2, 2, a.ptr, 2, b.ptr, 2));
    OK(rocblas_scopy(h, 4, b.ptr, 1, out.ptr, 1));
    OK(rocsolver_sgetrf(h, 3, 3, lu.ptr, 3, pivots.ptr, info.ptr + 1));
    OK(rocsolver_sgetrs(h, rocblas_operation_transpose, 3, 1, lu.ptr, 3, pivots.ptr, rhs.ptr, 3));
    OK(rocsolver_sgeqrf(h, 2, 1, q.ptr, 2, tau.ptr));
    OK(rocsolver_sorgqr(h, 2, 2, 1, q.ptr, 2, tau.ptr));
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP(hipGraphDestroy(graph));
    hipStream_t selected{};
    rocblas_pointer_mode mode{};
    OK(rocblas_get_pointer_mode(h, &mode));
    OK(rocblas_get_stream(h, &selected));
    CHECK(mode == rocblas_pointer_mode_device && selected == stream);
    for (float t : {1.f, -2.f}) {
        // The lower triangle contains a guard, not a second copy of A.
        a.write({4, -37, 2, 5});
        b.write({10 * t, 17 * t, 6 * t, -t});
        lu.write({0, 0, -1, 2, 0, 0, 0, 4, 0});
        rhs.write({-3 * t, 2 * t, 8 * t});
        q.write({3, 4, 99, 99});
        info.write({-1, -1});
        HIP(hipGraphLaunch(exec, stream));
        HIP(hipStreamSynchronize(stream));
        CHECK(info.read() == std::vector<int>({0, 0}));
        CHECK(a.read() == std::vector<float>({2, -37, 1, 2}));
        CHECK(out.read() == std::vector<float>({t, 3 * t, 2 * t, -t}));
        CHECK(pivots.read() == std::vector<int>({3, 3, 3}));
        CHECK(rhs.read() == std::vector<float>({t, 2 * t, 3 * t}));
        auto Q = q.read();
        CHECK(std::abs(tau.read()[0] - 1.6f) < 1e-5f);
        CHECK(std::abs(Q[0] + .6f) < 1e-5f && std::abs(Q[1] + .8f) < 1e-5f);
        CHECK(std::abs(Q[2] + .8f) < 1e-5f && std::abs(Q[3] - .6f) < 1e-5f);
    }
    HIP(hipGraphExecDestroy(exec));
}

// The adapter destroys each temporary solver before capture ends. Its
// scratch must stay live through graph instantiation and repeated launches.
void large(rocblas_handle h, hipStream_t stream) {
    constexpr int n = 300, nrhs = 17;
    Buffer<float> a(n * n), b(n * nrhs), lu(n * n), x(n * nrhs), q(n * n), tau(n), y(n * nrhs);
    Buffer<int> info(2), ipiv(n);
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    OK(rocsolver_spotrf(h, rocblas_fill_lower, n, a.ptr, n, info.ptr));
    OK(rocsolver_spotrs(h, rocblas_fill_lower, n, nrhs, a.ptr, n, b.ptr, n));
    OK(rocsolver_sgetrf(h, n, n, lu.ptr, n, ipiv.ptr, info.ptr + 1));
    OK(rocsolver_sgetrs(h, rocblas_operation_none, n, nrhs, lu.ptr, n, ipiv.ptr, x.ptr, n));
    OK(rocsolver_sgeqrf(h, n, n, q.ptr, n, tau.ptr));
    OK(rocsolver_sormqr(h, rocblas_side_left, rocblas_operation_none, n, nrhs, n, q.ptr, n,
                        tau.ptr, y.ptr, n));
    OK(rocsolver_sorgqr(h, n, n, n, q.ptr, n, tau.ptr));
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP(hipGraphDestroy(graph));
    for (float d : {4.f, 9.f}) {
        std::vector<float> data(n * n), rhs(n * nrhs);
        for (int j = 0; j < n; ++j) data[j * (n + 1)] = d;
        for (int i = 0; i < n * nrhs; ++i) rhs[i] = d * ((i % 13) - 6);
        a.write(data);
        lu.write(data);
        data[n - 1] = d;
        q.write(data);
        b.write(rhs);
        x.write(rhs);
        y.write(rhs);
        info.write({-1, -1});
        HIP(hipGraphLaunch(exec, stream));
        HIP(hipStreamSynchronize(stream));
        CHECK(info.read() == std::vector<int>({0, 0}));
        auto chol = b.read(), sol = x.read(), applied = y.read(), full = q.read();
        CHECK(std::abs(full[0] + std::sqrt(.5f)) < 1e-5);
        for (int i = 0; i < n * nrhs; ++i) {
            CHECK(std::abs(chol[i] - rhs[i] / d) < 1e-5 && std::abs(sol[i] - rhs[i] / d) < 1e-5);
            double expected = 0;
            for (int j = 0; j < n; ++j)
                expected += double(full[j * n + i % n]) * rhs[i / n * n + j];
            CHECK(std::abs(applied[i] - expected) < 2e-5);
        }
    }
    HIP(hipGraphExecDestroy(exec));
}

void validate(rocblas_handle h) {
    Buffer<float> a(4), b(2);
    Buffer<int> info(1), pivots(2);
    constexpr auto lower = rocblas_fill_lower;
    constexpr auto ptr = rocblas_status_invalid_pointer;
    constexpr auto size = rocblas_status_invalid_size;
    CHECK(rocsolver_spotrf(nullptr, lower, 0, nullptr, 0, nullptr) ==
          rocblas_status_invalid_handle);
    CHECK(rocsolver_spotrf(h, rocblas_fill_full, 2, a.ptr, 2, info.ptr) ==
          rocblas_status_invalid_value);
    CHECK(rocsolver_spotrs(h, lower, 2, 1, a.ptr, 2, b.ptr, 1) == size);
    CHECK(rocsolver_sgetrf(h, 2, 2, a.ptr, 2, nullptr, info.ptr) == ptr);
    CHECK(rocsolver_sgetrf(h, 2, 2, a.ptr, 2, pivots.ptr, nullptr) == ptr);
    CHECK(rocsolver_sgetrs(h, static_cast<rocblas_operation>(-1), 2, 1, a.ptr, 2, pivots.ptr, b.ptr,
                           2) == rocblas_status_invalid_value);
    CHECK(rocsolver_sgetrs(h, rocblas_operation_none, 2, 1, a.ptr, 2, pivots.ptr, a.ptr, 2) == ptr);
    CHECK(rocsolver_sgeqrf(h, 2, 2, a.ptr + 1, 2, b.ptr) == ptr);
    CHECK(rocsolver_sorgqr(h, 2, 3, 1, a.ptr, 2, b.ptr) == size);
    CHECK(rocsolver_sorgqr(h, 2, 2, 3, a.ptr, 2, b.ptr) == size);
    CHECK(rocsolver_spotrf(h, lower, 257, a.ptr, 257, info.ptr) == ptr);
    a.write({4, 2, 2, 1});
    OK(rocsolver_spotrf(h, lower, 2, a.ptr, 2, info.ptr));
    CHECK(info.read()[0] == 2);
    a.write({1, 2, 2, 4});
    OK(rocsolver_sgetrf(h, 2, 2, a.ptr, 2, pivots.ptr, info.ptr));
    CHECK(info.read()[0] == 2);
    OK(rocsolver_sgetrf(h, 0, 2, nullptr, 0, nullptr, info.ptr));
    CHECK(info.read()[0] == 0);
    OK(rocsolver_sorgqr(h, 2, 2, 0, a.ptr, 2, nullptr));
    CHECK(a.read() == std::vector<float>({1, 0, 0, 1}));
}
} // namespace

int main() {
    rocblas_handle h{};
    hipStream_t stream{};
    HIP(hipStreamCreate(&stream));
    OK(rocblas_create_handle(&h));
    OK(rocblas_set_stream(h, stream));
    replay(h, stream);
    large(h, stream);
    OK(rocblas_set_stream(h, nullptr));
    validate(h);
    OK(rocblas_destroy_handle(h));
    HIP(hipStreamDestroy(stream));
    std::puts("rocSOLVER handle, stream, graph, factor and validation checks passed");
}
