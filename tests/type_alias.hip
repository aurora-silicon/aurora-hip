// Exercise file-scope and local type aliases across kernel and helper definitions.
#include <cstdio>
#include <hip/hip_runtime.h>

using Scalar = float;
using Sample = Scalar;
typedef unsigned int Position;
typedef Sample Element;

__device__ Sample add_position(Scalar value, Position lane) {
    return value + static_cast<Sample>(lane);
}

__global__ void add_indices(const Element input[], Scalar* output, Position n) {
    typedef Position Offset;
    Offset i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        output[i] = add_position(input[i], i);
}

template <class T> __device__ T adjust(T value, unsigned lane) {
    typedef T Number;
    using Result = Number;
    Number weight = static_cast<Number>(lane);
    return Result(value + weight);
}

template <class T> __global__ void alias_tile(const T* input, T* output) {
    typedef unsigned int Index;
    using Real = T;
    constexpr Index Width = 32u;
    __shared__ Real tile[Width];
    Index lane = threadIdx.x;
    Index i = blockIdx.x * Width + lane;
    tile[lane] = adjust<T>(input[i], lane);
    __syncthreads();
    typedef Real PairElement;
    PairElement pair[2] = {tile[lane], tile[Width - 1u - lane]};
    output[i] = pair[0] - pair[1] + Real(3);
}

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d failed %s\n", __LINE__, #expr);                          \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int main() {
    using Real = float;
    constexpr unsigned n = 96;
    Real *x, *y;
    int *a, *b;
    CHECK(hipMallocManaged(&x, n * sizeof(Real)) == hipSuccess);
    CHECK(hipMallocManaged(&y, n * sizeof(Real)) == hipSuccess);
    CHECK(hipMallocManaged(&a, n * sizeof(int)) == hipSuccess);
    CHECK(hipMallocManaged(&b, n * sizeof(int)) == hipSuccess);
    for (unsigned i = 0; i < n; ++i) {
        x[i] = float(i * i) * 0.125f;
        a[i] = int(i * i) - 75;
    }
    add_indices<<<3, 32>>>(x, y, n);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    for (Position i = 0; i < n; ++i)
        CHECK(y[i] == x[i] + Sample(i));
    alias_tile<float><<<3, 32>>>(x, y);
    CHECK(hipGetLastError() == hipSuccess);
    alias_tile<int><<<3, 32>>>(a, b);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    for (unsigned i = 0; i < n; ++i) {
        unsigned j = i ^ 31u;
        int delta = int(i % 32) - int(j % 32) + 3;
        CHECK(y[i] == x[i] - x[j] + float(delta));
        CHECK(b[i] == a[i] - a[j] + delta);
    }
    CHECK(hipFree(b) == hipSuccess);
    CHECK(hipFree(a) == hipSuccess);
    CHECK(hipFree(y) == hipSuccess);
    CHECK(hipFree(x) == hipSuccess);
    std::puts("File and local using and typedef aliases passed");
}
