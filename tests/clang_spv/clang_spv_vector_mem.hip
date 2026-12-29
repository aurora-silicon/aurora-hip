// Check the complete byte representation, including untouched guard bytes.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstddef>
#include <cstdio>
#include <cstring>

constexpr unsigned lanes = 32;
using I2 = int __attribute__((vector_size(2 * sizeof(int))));
using F2 = float __attribute__((vector_size(2 * sizeof(float))));
using I4 = int __attribute__((vector_size(4 * sizeof(int))));
using F4 = float __attribute__((vector_size(4 * sizeof(float))));
using H2 = _Float16 __attribute__((vector_size(2 * sizeof(_Float16))));
using H4 = _Float16 __attribute__((vector_size(4 * sizeof(_Float16))));
using H8 = _Float16 __attribute__((vector_size(8 * sizeof(_Float16))));
using B4 = unsigned char __attribute__((vector_size(4 * sizeof(unsigned char))));
using B8 = unsigned char __attribute__((vector_size(8 * sizeof(unsigned char))));
using B16 = unsigned char __attribute__((vector_size(16 * sizeof(unsigned char))));
using S2 = short __attribute__((vector_size(2 * sizeof(short))));
using S4 = short __attribute__((vector_size(4 * sizeof(short))));
using S8 = short __attribute__((vector_size(8 * sizeof(short))));
using L2 = long long __attribute__((vector_size(2 * sizeof(long long))));
using D2 = double __attribute__((vector_size(2 * sizeof(double))));

template <class T>
__global__ void copy_aligned(const T* src, T* dst) {
    dst[threadIdx.x] = src[threadIdx.x];
}

template <class T>
__global__ void copy_unaligned(const unsigned char* src, unsigned char* dst) {
    // Taking a misaligned T* would promise alignment to Clang. The two
    // byte addresses here have different offsets and no such promise.
    unsigned offset = threadIdx.x * sizeof(T);
    T value;
    __builtin_memcpy(&value, src + offset + 1, sizeof(T));
    __builtin_memcpy(dst + offset + 3, &value, sizeof(T));
}

// The input guarantees two-byte alignment and the output guarantees four.
// Neither is sufficient for double lanes.
__global__ void copy_partial(const short* src, unsigned* dst) {
    D2 pair;
    __builtin_memcpy(&pair, src + 1, sizeof(pair));
    __builtin_memcpy(dst + 1, &pair, sizeof(pair));
}

struct Record {
    int4 guard;
    int4 value;
};

__global__ void copy_field(const Record* src, Record* dst) {
    dst[threadIdx.x].value = src[threadIdx.x].value;
}

__global__ void exchange(const int4* src, int4* dst) {
    __shared__ int4 tile[lanes];
    unsigned i = threadIdx.x;
    tile[i] = src[i];
    __syncthreads();
    dst[i] = tile[i ^ 1];
}

__global__ void half_arithmetic(const H2* src, H2* dst) {
    unsigned i = threadIdx.x;
    H2 x = src[i];
    dst[i] = x * x + x;
}

__global__ void dots(const unsigned* input, unsigned* output) {
    unsigned a = input[0], b = input[1];
    output[0] = __ockl_sdot4(a, b, 0, false);
    output[1] = __ockl_udot4(a, b, 0, false);
#if defined(__gfx1030__)
    output[2] = __builtin_amdgcn_sdot4(a, b, 13, false);
    output[3] = __builtin_amdgcn_udot4(a, b, 7, false);
#else
    output[2] = __ockl_sdot4(a, b, 13, false);
    output[3] = __ockl_udot4(a, b, 7, false);
#endif
    output[4] = __ockl_sdot4(a, a, 0x7ffffffe, true);
    output[5] = __ockl_udot4(a, b, 0xfffffffeu, true);
}

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d failed %s\n", __LINE__, #expr); return 1; \
} } while (0)

template <class T>
int check_copy(unsigned char* src, unsigned char* dst) {
    constexpr unsigned size = sizeof(T) * lanes;
    unsigned char expected[size + 8];
    std::memset(dst, 0xa5, sizeof(expected));
    std::memset(expected, 0xa5, sizeof(expected));
    std::memcpy(expected, src, size);
    copy_aligned<<<1, lanes>>>(reinterpret_cast<T*>(src), reinterpret_cast<T*>(dst));
    CHECK(!hipGetLastError() && !hipDeviceSynchronize());
    CHECK(!std::memcmp(expected, dst, sizeof(expected)));
    std::memset(dst, 0xa5, sizeof(expected));
    std::memset(expected, 0xa5, sizeof(expected));
    std::memcpy(expected + 3, src + 1, size);
    copy_unaligned<T><<<1, lanes>>>(src, dst);
    CHECK(!hipGetLastError() && !hipDeviceSynchronize());
    CHECK(!std::memcmp(expected, dst, sizeof(expected)));
    return 0;
}

int main() {
    constexpr unsigned size = lanes * sizeof(Record);
    unsigned char *src, *dst;
    CHECK(!hipMallocManaged(&src, size));
    CHECK(!hipMallocManaged(&dst, size));
    for (unsigned i = 0; i < size; ++i)
        src[i] = (i * 173 + i / 7) & 255;

    // HIP records can become integer copies. Exercise the actual LLVM
    // vector types separately, including vectors wider than four lanes.
    CHECK(!check_copy<int2>(src, dst));
    CHECK(!check_copy<int4>(src, dst));
    CHECK(!check_copy<uint4>(src, dst));
    CHECK(!check_copy<float2>(src, dst));
    CHECK(!check_copy<float4>(src, dst));
    CHECK(!check_copy<double2>(src, dst));
    CHECK(!check_copy<short2>(src, dst));
    CHECK(!check_copy<short4>(src, dst));
    CHECK(!check_copy<char4>(src, dst));
    CHECK(!check_copy<uchar4>(src, dst));
    CHECK(!check_copy<__half2>(src, dst));
    CHECK(!check_copy<I2>(src, dst));
    CHECK(!check_copy<F2>(src, dst));
    CHECK(!check_copy<I4>(src, dst));
    CHECK(!check_copy<F4>(src, dst));
    CHECK(!check_copy<H2>(src, dst));
    CHECK(!check_copy<H4>(src, dst));
    CHECK(!check_copy<H8>(src, dst));
    CHECK(!check_copy<B4>(src, dst));
    CHECK(!check_copy<B8>(src, dst));
    CHECK(!check_copy<B16>(src, dst));
    CHECK(!check_copy<S2>(src, dst));
    CHECK(!check_copy<S4>(src, dst));
    CHECK(!check_copy<S8>(src, dst));
    CHECK(!check_copy<L2>(src, dst));
    CHECK(!check_copy<D2>(src, dst));

    unsigned char expected[size];
    std::memset(dst, 0xa5, size);
    std::memset(expected, 0xa5, size);
    std::memcpy(expected + 4, src + 2, sizeof(D2));
    copy_partial<<<1, 1>>>(reinterpret_cast<short*>(src), reinterpret_cast<unsigned*>(dst));
    CHECK(!hipGetLastError() && !hipDeviceSynchronize());
    CHECK(!std::memcmp(expected, dst, size));

    std::memset(dst, 0xa5, size);
    std::memset(expected, 0xa5, size);
    for (unsigned i = 0; i < lanes; ++i) {
        unsigned offset = i * sizeof(Record) + offsetof(Record, value);
        std::memcpy(expected + offset, src + offset, sizeof(int4));
    }
    copy_field<<<1, lanes>>>(reinterpret_cast<Record*>(src), reinterpret_cast<Record*>(dst));
    CHECK(!hipGetLastError() && !hipDeviceSynchronize());
    CHECK(!std::memcmp(expected, dst, size));

    exchange<<<1, lanes>>>(reinterpret_cast<int4*>(src), reinterpret_cast<int4*>(dst));
    CHECK(!hipGetLastError() && !hipDeviceSynchronize());
    for (unsigned i = 0; i < lanes; ++i)
        CHECK(!std::memcmp(dst + i * sizeof(int4), src + (i ^ 1) * sizeof(int4), sizeof(int4)));

    auto x = reinterpret_cast<H2*>(src), y = reinterpret_cast<H2*>(dst);
    for (unsigned i = 0; i < lanes; ++i)
        x[i] = H2{_Float16(i), _Float16(-float(i))};
    half_arithmetic<<<1, lanes>>>(x, y);
    CHECK(!hipGetLastError() && !hipDeviceSynchronize());
    for (unsigned i = 0; i < lanes; ++i) {
        H2 result = x[i] * x[i] + x[i];
        CHECK(!std::memcmp(&y[i], &result, sizeof(result)));
    }

    auto input = reinterpret_cast<unsigned*>(src);
    input[0] = 0x80ff027fu;
    input[1] = 0x03fe8104u;
    constexpr int s = -128 * 3 + (-1) * (-2) + 2 * (-127) + 127 * 4;
    constexpr unsigned u = 128 * 3 + 255 * 254 + 2 * 129 + 127 * 4;
    const unsigned reference[] = {unsigned(s), u, unsigned(s + 13), u + 7, 0x7fffffff, 0xffffffff};
    dots<<<1, 1>>>(input, reinterpret_cast<unsigned*>(dst));
    CHECK(!hipGetLastError() && !hipDeviceSynchronize());
    CHECK(!std::memcmp(dst, reference, sizeof(reference)));
    CHECK(!hipFree(src) && !hipFree(dst));
    std::puts("Vector memory, half arithmetic and packed dot products passed");
}
