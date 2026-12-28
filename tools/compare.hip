// Identical warm, device-resident workloads for Aurora HIP and AMD HIP.
// Each sample includes host submission and a final synchronization.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#define HIPBLAS_USE_HIP_HALF
#include <hipblas/hipblas.h>
#include <aurora/decode.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"failed line %d: %s\n",__LINE__,#x); std::exit(1); } } while (false)
#define HIP(x) CHECK((x) == hipSuccess)

__global__ void triad(const float* a, const float* b, float* c) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    c[i] = a[i] + 2.0f * b[i];
}

template<class T> struct Buffer {
    T* ptr{};
    int n;
    Buffer(int count, T value) : n(count) {
        std::vector<T> host(n, value);
        HIP(hipMalloc(&ptr, n * sizeof(T)));
        HIP(hipMemcpy(ptr, host.data(), n * sizeof(T), hipMemcpyHostToDevice));
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { HIP(hipFree(ptr)); }
    void check(float expected) {
        std::vector<T> host(n);
        HIP(hipMemcpy(host.data(), ptr, n * sizeof(T), hipMemcpyDeviceToHost));
        for (auto v : host) CHECK(float(v) == expected);
    }
};

template<class F> void measure(const char* label, int count, F run, bool serial = false) {
    using Clock = std::chrono::steady_clock;
    auto batch = [&] {
        for (int j = 0; j < count; ++j) {
            run();
            if (serial) HIP(hipDeviceSynchronize());
        }
        if (!serial) HIP(hipDeviceSynchronize());
    };
    auto warm = Clock::now();
    do { batch(); } while (Clock::now() - warm < std::chrono::milliseconds(150));
    std::printf("%s", label);
    for (int sample = 0; sample < 7; ++sample) {
        auto start = Clock::now();
        batch();
        double us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        std::printf(" %.4f", us / count);
    }
    std::puts("");
    std::fflush(stdout);
}

int main() {
    hipDeviceProp_t props{};
    HIP(hipGetDeviceProperties(&props, 0));
    std::printf("device %s\n", props.name);
    {
        constexpr int n = 1 << 24;
        Buffer<float> a(n, 1), b(n, 3), c(n, 0);
        measure("roundtrip", 64, [&] {
            triad<<<1, 256>>>(a.ptr, b.ptr, c.ptr);
            HIP(hipGetLastError());
        }, true);
        float first{};
        HIP(hipMemcpy(&first, c.ptr, sizeof(first), hipMemcpyDeviceToHost));
        CHECK(first == 7);
        measure("triad", 16, [&] {
            triad<<<32768, 512>>>(a.ptr, b.ptr, c.ptr);
            HIP(hipGetLastError());
        });
        c.check(7);
    }
    hipblasHandle_t h{};
    CHECK(hipblasCreate(&h) == HIPBLAS_STATUS_SUCCESS);
    constexpr int m = 1024;
    {
        Buffer<float> a(m*m, .5f), b(m*m, .25f), c(m*m, 0);
        float one = 1, zero = 0;
        measure("sgemm", 6, [&] {
            CHECK(hipblasSgemm(h, HIPBLAS_OP_N, HIPBLAS_OP_N, m, m, m, &one,
                  a.ptr, m, b.ptr, m, &zero, c.ptr, m) == HIPBLAS_STATUS_SUCCESS);
        });
        c.check(128);
    }
    {
        hipblasHalf one = 1, zero = 0;
        Buffer<hipblasHalf> a(m*m, __float2half(.5f)), b(m*m, __float2half(.25f)), c(m*m, zero);
        measure("hgemm", 6, [&] {
            CHECK(hipblasHgemm(h, HIPBLAS_OP_N, HIPBLAS_OP_N, m, m, m, &one,
                  a.ptr, m, b.ptr, m, &zero, c.ptr, m) == HIPBLAS_STATUS_SUCCESS);
        });
        c.check(128);
    }
    CHECK(hipblasDestroy(h) == HIPBLAS_STATUS_SUCCESS);
    {
        constexpr int d = 4096;
        Buffer<float> x(d, 1), scale(d*d/32, .5f), out(d, 0);
        Buffer<unsigned> weights(d*d/8, 0x11111111u);
        measure("q4", 16, [&] {
            HIP(auroraLinearQ4(x.ptr, weights.ptr, scale.ptr, out.ptr, 1, d, d, 0, nullptr));
        });
        out.check(2048);
    }
    {
        constexpr int heads = 16, kv = 4, d = 64, length = 512;
        Buffer<float> q(heads*d, .25f), k(kv*d, .5f), v(kv*d, 2), out(heads*d, 0);
        Buffer<float> keys(kv*d*length, .5f), values(kv*d*length, 2);
        Buffer<int> pos(1, length);
        int steps = 0;
        measure("attention", 16, [&] {
            ++steps;
            HIP(auroraDecode(q.ptr, k.ptr, v.ptr, keys.ptr, values.ptr, pos.ptr, nullptr,
                             out.ptr, 1, heads, kv, length, d, 0, .125f, nullptr));
        });
        out.check(2);
        pos.check(length + steps);
    }
    std::puts("verified");
}
