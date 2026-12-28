#include "clang_spv_launches.hpp"

struct Increment {
    __device__ int operator()(int x) const { return x + 1; }
};

__global__ void apply(Increment* op, int* out) { *out = (*op)(*out); }

class Example {
  public:
    static __global__ void set(void* ptr, unsigned) {
        auto out = static_cast<int*>(ptr);
        *out = 43;
        printf("device debug %d\n", *out);
    }
};

__global__ void empty() { printf("device debug\n"); }

#ifdef USE_CATCH2
#include <catch2/catch_all.hpp>
TEST_CASE("empty kernel") {
    empty<<<1, 1>>>();
    REQUIRE(hipGetLastError() == hipSuccess);
    REQUIRE(hipDeviceSynchronize() == hipSuccess);
}

TEMPLATE_TEST_CASE("namespaced kernels", "", int, float) {
    TestType* ptr;
    REQUIRE(hipMallocManaged(&ptr, sizeof(TestType)) == hipSuccess);
    CHECK(check_launch(ptr));
    REQUIRE(hipFree(ptr) == hipSuccess);
}
#else
int main() {
    int* ptr;
    float* other;
    if (hipMallocManaged(&ptr, sizeof(int)) || hipMallocManaged(&other, sizeof(float)))
        return 1;
    if (!check_launch(ptr) || !check_launch(other))
        return 2;
    Example::set<<<dim3(1), dim3(1)>>>(reinterpret_cast<void*>(ptr), 0);
    if (hipGetLastError() || hipDeviceSynchronize() || *ptr != 43)
        return 3;
    Increment op;
    apply<<<1, 1>>>(&op, ptr);
    if (hipGetLastError() || hipDeviceSynchronize() || *ptr != 44)
        return 4;
    empty<<<1, 1>>>();
    if (hipGetLastError() || hipDeviceSynchronize())
        return 5;
    return hipFree(other) || hipFree(ptr);
}
#endif
