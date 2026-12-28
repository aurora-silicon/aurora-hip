// One source and CPU oracle for AMD HIP and Aurora's LLVM device frontend.
#include <cstdio>
#include <hip/hip_runtime.h>
#include <initializer_list>
#include <stdint.h>

struct Record {
    struct Coefficients {
        int32_t slope;
        int32_t bias;

        __device__ int32_t apply(uint8_t x) const { return slope * int32_t(x) + bias; }
    } coefficients;
    int64_t base;
};
static_assert(sizeof(Record) == 16);

template <class T, unsigned Stride> __device__ T sample(const T* data, unsigned i) {
    return *(data + i * Stride + 1);
}

__device__ int32_t transform(const Record* r, const uint8_t* bytes, unsigned i) {
    return r->coefficients.apply(sample<uint8_t, 3>(bytes, i));
}

__global__ void mix_records(const Record* records, const uint8_t* bytes, int64_t* out,
                            unsigned count, int32_t bias) {
    __shared__ int32_t tile[64];
    unsigned lane = threadIdx.x;
    unsigned i = blockIdx.x * blockDim.x + lane;
    tile[lane] = transform(records + i, bytes, i);
    __syncthreads();
    if (i < count)
        out[i] = records[i].base * 7 + tile[lane ^ (blockDim.x / 2)] + bias;
}

#define CHECK(call)                                                                                \
    do {                                                                                           \
        hipError_t status = (call);                                                                \
        if (status != hipSuccess) {                                                                \
            std::fprintf(stderr, "%s failed (%d)\n", #call, int(status));                          \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int main() {
    hipDeviceProp_t device{};
    CHECK(hipGetDeviceProperties(&device, 0));
    constexpr unsigned size = 192;
    constexpr unsigned count = size - 3;
    constexpr int32_t bias = -905;
    Record* records;
    uint8_t* bytes;
    int64_t* output;
    CHECK(hipMallocManaged(&records, size * sizeof(Record)));
    CHECK(hipMallocManaged(&bytes, 4 + 3 * size));
    CHECK(hipMallocManaged(&output, (size + 1) * sizeof(int64_t)));
    for (unsigned i = 0; i < size; ++i) {
        records[i] = {{int(i % 17) - 8, int(i) - 87}, (int64_t(i) - 97) * 0x100000003LL};
        output[i] = -1;
    }
    output[size] = -1;
    for (unsigned i = 0; i < 4 + 3 * size; ++i)
        bytes[i] = uint8_t(i * 29 + 127);

    // Exercise two specializations and subviews with different byte offsets.
    for (unsigned width : {32u, 64u}) {
        mix_records<<<size / width, width>>>(records, bytes + 4, output + 1, count, bias);
        CHECK(hipGetLastError());
        CHECK(hipDeviceSynchronize());
        if (output[0] != -1)
            return 1;
        for (unsigned i = 0; i < size; ++i) {
            unsigned j = i ^ (width / 2);
            auto coeff = records[j].coefficients;
            int64_t expected =
                i < count ? records[i].base * 7 + bias + coeff.bias + coeff.slope * bytes[5 + j * 3]
                          : -1;
            if (output[i + 1] != expected) {
                std::fprintf(stderr, "block %u, i=%u, got %lld, expected %lld\n", width, i,
                             (long long)output[i + 1], (long long)expected);
                return 1;
            }
            output[i + 1] = -1;
        }
    }
    CHECK(hipFree(output));
    CHECK(hipFree(bytes));
    CHECK(hipFree(records));
    std::printf("Record mixing passed on %s\n", device.name);
}
