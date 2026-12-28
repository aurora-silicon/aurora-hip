// SPDX-License-Identifier: MIT
// Exercise Clang's own host stubs, including address-taken specializations,
// a pointer inside an aggregate, and a launch through a captured graph.
#include <hip/hip_runtime.h>
#include <cstdio>

struct Output {
    unsigned* data;
    unsigned offset;
};

template<unsigned Bias>
static __global__ void exchange(Output out, unsigned selector) {
    unsigned lane = threadIdx.x;
    unsigned neighbor = __builtin_amdgcn_update_dpp(0, lane, 0xb1, 15, 15, true);
    unsigned other = __builtin_amdgcn_ds_swizzle(lane, 0x401f);
    unsigned last = __builtin_amdgcn_permlanex16(0, lane, ~0u, ~0u, false, false);
    unsigned packed = __builtin_amdgcn_perm(0x44332211, 0x88776655, selector);
    int dot = __builtin_amdgcn_sdot4(0x01020304, 0x02020202, 0, false);
    float accum = 1;
    asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(accum) : "v"(0x40003c00), "v"(0x3c004000));
    out.data[lane + out.offset] = neighbor + 32 * other + 1024 * last + packed +
                                   dot + unsigned(accum) + Bias;
}

#define CHECK(call) do { if (auto rc = (call)) { \
    std::fprintf(stderr, "%d: %s\n", __LINE__, hipGetErrorString(rc)); return 1; } } while (0)

int main() {
    hipDeviceProp_t props{};
    CHECK(hipGetDeviceProperties(&props, 0));
    if (props.warpSize != 32) return 2;
    unsigned* data;
    CHECK(hipMallocManaged(&data, 64 * sizeof(unsigned)));
    hipStream_t stream;
    CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed));
    auto kernel = exchange<7>;
    kernel<<<1, 32, 0, stream>>>(Output{data, 0}, 0x06070401);
    exchange<11><<<1, 32, 0, stream>>>(Output{data, 32}, 0x06070401);
    CHECK(hipGetLastError());
    hipGraph_t graph;
    hipGraphExec_t exec;
    CHECK(hipStreamEndCapture(stream, &graph));
    CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CHECK(hipGraphLaunch(exec, stream));
    CHECK(hipStreamSynchronize(stream));
    for (unsigned i = 0; i < 64; ++i) {
        unsigned lane = i % 32;
        unsigned expected = (lane ^ 1) + 32 * (lane ^ 16) + 1024 * ((lane ^ 16) | 15)
                          + 0x33441166 + 20 + 5 + (i < 32 ? 7 : 11);
        if (data[i] != expected) {
            std::fprintf(stderr, "lane %u got %x expected %x\n", i, data[i], expected);
            return 3;
        }
    }
    CHECK(hipGraphExecDestroy(exec));
    CHECK(hipGraphDestroy(graph));
    CHECK(hipStreamDestroy(stream));
    CHECK(hipFree(data));
}
