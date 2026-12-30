// Exercise addresses that cannot be represented by a descriptor and subview.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstdio>

#define CHECK(x) do { if (!(x)) { std::printf("line %d failed %s\n", __LINE__, #x); return 1; } } while (0)
#define OK(x) CHECK((x) == hipSuccess)

struct TensorView {
    float* data;
    int64_t stride;
    int n;
};
struct Pair {
    int bias;
    TensorView views[2];
};
struct Batch {
    int weight[64];
    Pair pair;
};
struct Quant {
    __half scale;
    uint8_t bytes[16];
};

__device__ int total = 42;

__global__ void direct(float* device, float* managed, float* host, float* optional, int iterations) {
    int i = threadIdx.x;
    float* p = (i & 1) ? managed : device;
    float sum = optional == nullptr ? 1 : optional[i];
    for (int j = 0; j < iterations; ++j) {
        sum += p[i];
        p = (i + j) & 1 ? device : managed;
    }
    host[i] = sum;
}

__global__ void nested(Pair pair, float* out) {
    int i = threadIdx.x;
    const TensorView& view = pair.views[i & 1];
    if (i < view.n) out[i] = view.data[i * view.stride] + pair.bias;
}

__global__ void indirect(Batch batch, float* out, int index) {
    const TensorView& view = batch.pair.views[index & 1];
    out[index] += batch.weight[index] + view.data[view.stride] + total;
}

__global__ void gather(float*** tables, float** rows, float* out) {
    int i = threadIdx.x;
    float* row = tables[0][i & 1];
    out[i] = row[i] + rows[1 - (i & 1)][i];
    if (!i) rows[2] = row + 1;
}

__global__ void addresses(int* symbol, float* device, uintptr_t* out, int64_t delta) {
    uintptr_t raw = reinterpret_cast<uintptr_t>(device);
    out[0] = raw;
    out[1] = reinterpret_cast<uintptr_t>(&total);
    out[2] = symbol == &total && *symbol == 42;
    out[3] = *reinterpret_cast<float*>(raw + sizeof(float));
    // Inspect the high bits of a byte offset without dereferencing it.
    out[4] = reinterpret_cast<uintptr_t>(reinterpret_cast<uint8_t*>(device) + delta);
}

__global__ void unpack(const Quant* blocks, uint8_t* codes, float* out) {
    int i = threadIdx.x;
    const Quant& block = blocks[i >> 4];
    uint8_t code = block.bytes[i & 15] & 15;
    codes[i] = code;
    out[i] = __half2float(block.scale) * code;
}

// Regression: a BDA kernel with a Private/Workgroup pointer merged against an
// uninitialized (poison/undef) path across structured branches must canonicalize
// before the merge block rather than emitting OpUConvert between OpPhis.
__global__ void poison_ptr_phi(const int* mode, int* out, int n) {
    __shared__ int sbuf[16];
    int lbuf[8];
    int i = threadIdx.x;
    sbuf[i & 15] = i * 3 + 1;
    for (int k = 0; k < 8; ++k) lbuf[k] = i * 10 + k;
    __syncthreads();

    int* p_priv;
    int* p_wg;
    bool has_priv = false;
    bool has_wg = false;
    for (int step = 0; step < n; ++step) {
        int m = mode[step];
        if (m == 1) {
            p_priv = &lbuf[(i + step) & 7];
            has_priv = true;
        } else if (m == 2) {
            p_wg = &sbuf[(i + step) & 15];
            has_wg = true;
        } else if (m == 3 && has_priv) {
            *p_priv += 5;
        } else if (m == 4 && has_wg) {
            out[i] += *p_wg;
        }
    }
    if (has_priv) out[i] += *p_priv;
}

int main(int argc, char** argv) {
    float initial[8] = {2, 3, 5, 7, 11, 13, 17, 19};
    float *device, *managed, *host;
    OK(hipMalloc(&device, sizeof(initial)));
    OK(hipMemcpy(device, initial, sizeof(initial), hipMemcpyHostToDevice));
    OK(hipMallocManaged(&managed, sizeof(initial)));
    OK(hipHostMalloc(&host, sizeof(initial)));
    for (int i = 0; i < 8; ++i) managed[i] = float(100 + i);

    direct<<<1, 8>>>(device, managed, host, nullptr, 3);
    OK(hipGetLastError());
    OK(hipDeviceSynchronize());
    for (int i = 0; i < 8; ++i)
        CHECK(host[i] == 1 + initial[i] + managed[i] + (i & 1 ? managed[i] : initial[i]));
    direct<<<1, 8>>>(device, managed, host, managed, 0);
    OK(hipGetLastError());
    OK(hipDeviceSynchronize());
    for (int i = 0; i < 8; ++i) CHECK(host[i] == managed[i]);

    Pair pair{9, {{device + 7, -1, 8}, {managed, 1, 8}}};
    nested<<<1, 8>>>(pair, host);
    OK(hipGetLastError());
    OK(hipDeviceSynchronize());
    for (int i = 0; i < 8; ++i)
        CHECK(host[i] == 9 + (i & 1 ? managed[i] : initial[7 - i]));
    pair.bias = 10;
    void* args[] = {&pair, &host};
    OK(hipLaunchKernel(reinterpret_cast<const void*>(nested), 1, 8, args, 0, nullptr));
    OK(hipDeviceSynchronize());
    for (int i = 0; i < 8; ++i)
        CHECK(host[i] == 10 + (i & 1 ? managed[i] : initial[7 - i]));

    if (argc > 1) {
        hipModule_t module;
        hipFunction_t fn;
        OK(hipModuleLoad(&module, argv[1]));
        OK(hipModuleGetFunction(&fn, module, "lookup"));
        void* params[] = {&pair.views[1], &host};
        OK(hipModuleLaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, nullptr, params, nullptr));
        OK(hipDeviceSynchronize());
        CHECK(host[0] == managed[1] + 5);
        OK(hipModuleUnload(module));
    }

    float **rows, ***tables;
    float* pointers[] = {device, device + 4, nullptr};
    OK(hipMalloc(&rows, sizeof(pointers)));
    OK(hipMalloc(&tables, sizeof(rows)));
    OK(hipMemcpy(rows, pointers, sizeof(pointers), hipMemcpyHostToDevice));
    OK(hipMemcpy(tables, &rows, sizeof(rows), hipMemcpyHostToDevice));
    gather<<<1, 4>>>(tables, rows, host);
    OK(hipGetLastError());
    OK(hipMemcpy(pointers, rows, sizeof(pointers), hipMemcpyDeviceToHost));
    CHECK(pointers[2] == device + 1);
    for (int i = 0; i < 4; ++i) CHECK(host[i] == initial[i] + initial[i + 4]);

    int* symbol;
    uintptr_t* seen;
    OK(hipGetSymbolAddress(reinterpret_cast<void**>(&symbol), HIP_SYMBOL(total)));
    OK(hipMallocManaged(&seen, 5 * sizeof(uintptr_t)));
    constexpr int64_t delta = (1LL << 33) + 3;
    addresses<<<1, 1>>>(symbol, device, seen, delta);
    OK(hipGetLastError());
    OK(hipDeviceSynchronize());
    CHECK(seen[0] == reinterpret_cast<uintptr_t>(device));
    CHECK(seen[1] == reinterpret_cast<uintptr_t>(symbol));
    CHECK(seen[2] == 1 && seen[3] == 3 && seen[4] == seen[0] + delta);

    Quant* blocks;
    uint8_t* codes;
    float* decoded;
    OK(hipMallocManaged(&blocks, 2 * sizeof(Quant)));
    OK(hipMallocManaged(&codes, 33));
    OK(hipMallocManaged(&decoded, 32 * sizeof(float)));
    for (int i = 0; i < 32; ++i) {
        blocks[i / 16].scale = __float2half(i < 16 ? 0.5f : 2.f);
        blocks[i / 16].bytes[i % 16] = 0xa0 | (i & 15);
    }
    codes[0] = 77;
    unpack<<<1, 32>>>(blocks, codes + 1, decoded);
    OK(hipGetLastError());
    OK(hipDeviceSynchronize());
    CHECK(codes[0] == 77);
    for (int i = 0; i < 32; ++i) {
        CHECK(codes[i + 1] == (i & 15));
        CHECK(decoded[i] == (i & 15) * (i < 16 ? 0.5f : 2.f));
    }

    int *modes, *phi_out;
    OK(hipMallocManaged(&modes, 4 * sizeof(int)));
    OK(hipMallocManaged(&phi_out, 16 * sizeof(int)));
    modes[0] = 1; modes[1] = 2; modes[2] = 3; modes[3] = 4;
    for (int i = 0; i < 16; ++i) phi_out[i] = 0;
    poison_ptr_phi<<<1, 16>>>(modes, phi_out, 4);
    OK(hipGetLastError());
    OK(hipDeviceSynchronize());
    for (int i = 0; i < 16; ++i) {
        int expect_wg = (((i + 1) & 15) * 3 + 1);
        int expect_priv = i * 10 + (i & 7) + 5;
        CHECK(phi_out[i] == expect_wg + expect_priv);
    }
    OK(hipFree(phi_out));
    OK(hipFree(modes));

    // Every node needs its own snapshot, including the hidden symbol address.
    hipStream_t stream;
    hipGraph_t graph;
    hipGraphExec_t exec;
    OK(hipStreamCreate(&stream));
    Batch batch{{}, pair};
    for (int i = 0; i < 8; ++i) host[i] = 0;
    OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    for (int i = 0; i < 8; ++i) {
        batch.weight[i] = i * 10;
        indirect<<<1, 1, 0, stream>>>(batch, host, i);
        OK(hipGetLastError());
        batch.weight[i] = -1;
    }
    OK(hipStreamEndCapture(stream, &graph));
    OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    OK(hipGraphLaunch(exec, stream));
    OK(hipGraphLaunch(exec, stream));
    OK(hipStreamSynchronize(stream));
    for (int i = 0; i < 8; ++i)
        CHECK(host[i] == 2 * (i * 10 + (i & 1 ? managed[1] : initial[6]) + 42));
    OK(hipGraphExecDestroy(exec));
    OK(hipGraphDestroy(graph));
    OK(hipStreamDestroy(stream));
    OK(hipFree(decoded));
    OK(hipFree(codes));
    OK(hipFree(blocks));
    OK(hipFree(seen));
    OK(hipFree(tables));
    OK(hipFree(rows));
    OK(hipHostFree(host));
    OK(hipFree(managed));
    OK(hipFree(device));
    std::puts("buffer device addresses passed");
}
