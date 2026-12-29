// Standalone test, run from the project root after a static Release build.
// glslc -fshader-stage=compute -std=460core --target-env=vulkan1.2 -DGRAPH_SHADER -mfmt=c tests/graph_perf.cpp -o build/graph_direct.inc
// glslc -fshader-stage=compute -std=460core --target-env=vulkan1.2 -DGRAPH_SHADER -DINDIRECT -mfmt=c tests/graph_perf.cpp -o build/graph_indirect.inc
// c++ -O3 -std=c++17 -Iinclude -Ibuild tests/graph_perf.cpp build/libaurora_hip.a -lvulkan -pthread -o build/graph_perf
// For the pre-compilation runtime, compile the C++ test with -DGRAPH_LEGACY_RUNTIME
// and pass --baseline. Its internal API predates the recording counters.
#ifdef GRAPH_SHADER
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
layout(local_size_x_id = 0) in;
layout(buffer_reference, std430, buffer_reference_align = 4) buffer Data { uint v[]; };
#ifdef INDIRECT
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Args {
    uint64_t dst;
    layout(offset = 188) uint delta;
};
layout(push_constant) uniform Address { Args args; } pc;
void main() {
    Data(pc.args.dst).v[gl_GlobalInvocationID.x] += pc.args.delta;
}
#else
layout(push_constant, std430) uniform Args {
    uint64_t dst;
    uint delta;
    uint spill;
    uint64_t scratch;
    uint stride;
} pc;
void main() {
    if (gl_LocalInvocationIndex != 0) return;
    uint i = gl_WorkGroupID.x;
    uint value = pc.delta;
    if (pc.spill != 0) {
        Data slab = Data(pc.scratch + uint64_t(i) * pc.stride);
        slab.v[10239] = value + i;
        memoryBarrierBuffer();
        value = slab.v[10239] - i;
    }
    Data(pc.dst).v[i] += value;
}
#endif
#else
#include "../src/internal.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

static const uint32_t direct[] =
#include "graph_direct.inc"
;
static const uint32_t indirect[] =
#include "graph_indirect.inc"
;

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d failed: %s\n", __LINE__, #expr); std::exit(1); } } while (0)
#define OK(expr) CHECK((expr) == hipSuccess)

struct Direct {
    uint64_t dst;
    uint32_t delta, spill;
    uint64_t scratch;
    uint32_t stride;
};
struct Indirect {
    uint64_t dst;
    uint32_t padding[45], delta;
};
static_assert(offsetof(Direct, scratch) == 16 && offsetof(Indirect, delta) == 188);

static void add(hipStream_t stream, uint32_t* dst, unsigned grid, unsigned delta,
                bool large, bool spill = false, unsigned block = 1) {
    const void* refs[] = {dst};
    auto address = aurora::deviceAddress(dst);
    Direct small{address, delta, spill, 0, 0};
    Indirect big{address, {}, delta};
    OK(aurora::launchBda(grid, block, 0, stream, large ? indirect : direct,
                         large ? sizeof(indirect) : sizeof(direct),
                         large ? static_cast<const void*>(&big) : &small,
                         large ? sizeof(big) : sizeof(small), refs, 1, 0, false, large,
                         false, false, false, 0, 0, nullptr, nullptr, spill ? 40960 : 0,
                         offsetof(Direct, scratch)));
}

#ifndef GRAPH_LEGACY_RUNTIME
static void checkUnits() {
    CHECK(aurora::appleGpuCores("Apple G17D (B1)") == 80);
    CHECK(aurora::appleGpuCores("Apple G17C (B1)") == 40);
    CHECK(aurora::appleGpuCores("Apple A18 Pro (G17P B0)") == 6);
    CHECK(aurora::appleGpuCores("Apple M4 Max (G16C B0)") == 40);
    CHECK(aurora::appleGpuCores("Apple M4 Pro (G16S B1)") == 20);
    CHECK(aurora::appleGpuCores("Apple G16G (A0)") == 10);
    CHECK(aurora::appleGpuCores("Apple G15S") == 18);
    CHECK(aurora::appleGpuCores("Apple G14D") == 76);
    CHECK(aurora::appleGpuCores("Apple G13G") == 8);
    CHECK(!aurora::appleGpuCores("Apple G17DX"));
    CHECK(!aurora::appleGpuCores("unknown"));
    auto query = [] {
        hipDeviceProp_t p{};
        int units;
        OK(hipGetDeviceProperties(&p, 0));
        OK(hipDeviceGetAttribute(&units, hipDeviceAttributeMultiprocessorCount, 0));
        CHECK(units > 0 && units == p.multiProcessorCount);
        OK(hipDeviceGetAttribute(&units, hipDeviceAttributePhysicalMultiProcessorCount, 0));
        CHECK(units == p.multiProcessorCount);
        return units;
    };
    constexpr auto key = "AURORA_HIP_CU_COUNT";
    const char* initial = std::getenv(key);
    std::string saved = initial ? initial : "";
    CHECK(!unsetenv(key));
    int detected = query();
    CHECK(!setenv(key, "80", 1));
    CHECK(query() == 80);
    uint32_t mask[3];
    OK(hipExtStreamGetCUMask(nullptr, 3, mask));
    CHECK(mask[0] == UINT32_MAX && mask[1] == UINT32_MAX && mask[2] == 0xffff);
    for (auto invalid : {"0", "-1", "12x", "2147483648", ""}) {
        CHECK(!setenv(key, invalid, 1));
        CHECK(query() == detected);
    }
    CHECK(!(initial ? setenv(key, saved.c_str(), 1) : unsetenv(key)));
    std::printf("Detected %d compute units, override and attribute checks passed\n", detected);
}

static void checkDiamond(hipStream_t stream) {
    constexpr unsigned n = 256, bytes = n * sizeof(uint32_t);
    uint32_t* data;
    OK(hipMallocManaged(&data, 4 * bytes));
    hipGraph_t child, graph;
    hipGraphNode_t root, left, right, join, overwrite, nested, optional, tail;
    OK(hipGraphCreate(&child, 0));
    // Add the source last so the planner must also handle backward edges.
    OK(hipGraphAddMemcpyNode1D(&left, child, nullptr, 0, data + n, data, bytes, hipMemcpyDeviceToDevice));
    OK(hipGraphAddMemcpyNode1D(&right, child, nullptr, 0, data + 2 * n, data, bytes, hipMemcpyDeviceToDevice));
    hipMemsetParams fill{data, 4, 1, 0, 17, n};
    OK(hipGraphAddMemsetNode(&root, child, nullptr, 0, &fill));
    hipGraphNode_t from[] = {root, root}, to[] = {left, right};
    OK(hipGraphAddDependencies(child, from, to, 2));
    OK(hipGraphAddEmptyNode(&join, child, to, 2));
    fill.value = 23;
    OK(hipGraphAddMemsetNode(&overwrite, child, &join, 1, &fill));
    OK(hipGraphCreate(&graph, 0));
    OK(hipGraphAddChildGraphNode(&nested, graph, nullptr, 0, child));
    fill.value = 29;
    OK(hipGraphAddMemsetNode(&optional, graph, &nested, 1, &fill));
    OK(hipGraphAddMemcpyNode1D(&tail, graph, &optional, 1, data + 3 * n, data, bytes, hipMemcpyDeviceToDevice));
    hipGraphExec_t exec;
    OK(hipGraphInstantiate(&exec, graph));
    OK(hipGraphNodeSetEnabled(exec, optional, 0));
    auto before = aurora::recordedGraphBarriers();
    for (int i = 0; i < 16; ++i) OK(hipGraphLaunch(exec, stream));
    OK(hipDeviceSynchronize());
    CHECK(aurora::recordedGraphBarriers() - before == 3);
    for (unsigned i = 0; i < n; ++i) {
        CHECK(data[i] == 23 && data[3 * n + i] == 23);
        CHECK(data[n + i] == 17 && data[2 * n + i] == 17);
    }
    OK(hipGraphNodeSetEnabled(exec, optional, 1));
    before = aurora::recordedGraphBarriers();
    OK(hipGraphLaunch(exec, stream));
    OK(hipDeviceSynchronize());
    CHECK(aurora::recordedGraphBarriers() - before == 4);
    for (unsigned i = 0; i < n; ++i) CHECK(data[3 * n + i] == 29);
    OK(hipGraphExecDestroy(exec));
    OK(hipGraphDestroy(graph));
    OK(hipGraphDestroy(child));
    OK(hipFree(data));
}

static void checkStreams(hipStream_t stream) {
    constexpr unsigned n = 64, bytes = n * sizeof(uint32_t);
    uint32_t* data;
    OK(hipMallocManaged(&data, 4 * bytes));
    hipStream_t branches[3];
    hipEvent_t fork, done[3];
    OK(hipEventCreate(&fork));
    for (int i = 0; i < 3; ++i) {
        OK(hipStreamCreate(&branches[i]));
        OK(hipEventCreate(&done[i]));
    }
    hipGraph_t graph;
    OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    OK(hipMemsetAsync(data, 0, 4 * bytes, stream));
    OK(hipEventRecord(fork, stream));
    for (auto branch : branches) OK(hipStreamWaitEvent(branch, fork, 0));
    add(stream, data, n, 3, false, true);
    add(branches[0], data + n, n, 5, true);
    add(branches[1], data + 2 * n, n, 7, false, true);
    OK(hipMemsetAsync(data + 3 * n, 1, bytes, branches[2]));
    for (int i = 0; i < 3; ++i) {
        OK(hipEventRecord(done[i], branches[i]));
        OK(hipStreamWaitEvent(stream, done[i], 0));
    }
    add(stream, data, 4 * n, 11, true);
    OK(hipStreamEndCapture(stream, &graph));
    hipGraphExec_t exec;
    OK(hipGraphInstantiate(&exec, graph));
    auto before = aurora::recordedGraphBarriers();
    for (int i = 0; i < 32; ++i) OK(hipGraphLaunch(exec, stream));
    OK(hipDeviceSynchronize());
    // Two level boundaries plus one mandatory scratch dependency. The
    // second spill and the transfer must both be visible at the join.
    CHECK(aurora::recordedGraphBarriers() - before == 3);
    for (unsigned i = 0; i < n; ++i) {
        CHECK(data[i] == 14 && data[n + i] == 16);
        CHECK(data[2 * n + i] == 18 && data[3 * n + i] == 0x01010101u + 11);
    }
    OK(hipGraphExecDestroy(exec));
    OK(hipGraphDestroy(graph));
    OK(hipEventDestroy(fork));
    for (int i = 0; i < 3; ++i) {
        OK(hipEventDestroy(done[i]));
        OK(hipStreamDestroy(branches[i]));
    }
    OK(hipFree(data));
}

// Model the training DAG with small vector kernels, isolating dispatch and
// synchronization costs from the arithmetic of a particular transformer.
static void benchmarkWaves(hipStream_t stream) {
    constexpr unsigned layers = 24, tensors = 64, n = 4096;
    uint32_t* data;
    OK(hipMallocManaged(&data, tensors * n * sizeof(uint32_t)));
    std::fill_n(data, tensors * n, 0);
    hipGraph_t graph;
    OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    unsigned expected[tensors]{};
    std::vector<hipGraphNode_t> parents;
    auto wave = [&](unsigned width) {
        std::vector<hipGraphNode_t> nodes;
        for (unsigned i = 0; i < width; ++i) {
            OK(hipStreamUpdateCaptureDependencies(stream, parents.data(), parents.size(),
                                                  hipStreamSetCaptureDependencies));
            add(stream, data + i * n, n / 64, i + 1, true, false, 64);
            expected[i] += i + 1;
            hipStreamCaptureStatus status;
            const hipGraphNode_t* deps;
            size_t count;
            OK(hipStreamGetCaptureInfo_v2(stream, &status, nullptr, nullptr, &deps, &count));
            CHECK(count == 1);
            nodes.push_back(deps[0]);
        }
        parents.swap(nodes);
    };
    for (unsigned layer = 0; layer < layers; ++layer) {
        wave(3); // Q/K/V
        wave(2); // gate/up
    }
    for (unsigned layer = 0; layer < layers; ++layer) wave(2); // dX/dW
    wave(tensors); // AdamW
    OK(hipStreamEndCapture(stream, &graph));
    hipGraphExec_t exec[2];
    uint64_t barriers[2];
    constexpr int warmups = 10, rounds = 12, repeats = 50;
    for (int mode : {0, 1}) {
        CHECK(!setenv("AURORA_HIP_GRAPH_WAVEFRONT_BARRIERS", mode ? "1" : "0", 1));
        OK(hipGraphInstantiate(&exec[mode], graph));
        auto before = aurora::recordedGraphBarriers();
        auto issued = aurora::submitted();
        for (int i = 0; i < warmups; ++i) OK(hipGraphLaunch(exec[mode], stream));
        OK(hipDeviceSynchronize());
        CHECK(aurora::submitted() - issued == warmups);
        barriers[mode] = aurora::recordedGraphBarriers() - before;
        CHECK(barriers[mode] == (mode ? 3 * layers : 7 * layers + tensors - 1));
    }
    std::vector<double> timings[2];
    using Clock = std::chrono::steady_clock;
    for (int round = 0; round < rounds; ++round) {
        for (int mode : {round % 2, 1 - round % 2}) {
            auto begin = Clock::now();
            for (int i = 0; i < repeats; ++i) {
                OK(hipGraphLaunch(exec[mode], stream));
                OK(hipDeviceSynchronize());
            }
            auto us = std::chrono::duration<double, std::micro>(Clock::now() - begin).count();
            timings[mode].push_back(us / repeats);
        }
        std::printf("Pair %2d per-node %.2f wavefront %.2f us/launch incl sync\n",
                    round + 1, timings[0].back(), timings[1].back());
    }
    for (unsigned i = 0; i < tensors * n; ++i)
        CHECK(data[i] == expected[i / n] * 2 * (warmups + rounds * repeats));
    auto median = [](std::vector<double>& samples) {
        std::sort(samples.begin(), samples.end());
        return (samples[rounds / 2 - 1] + samples[rounds / 2]) / 2;
    };
    double control = median(timings[0]), candidate = median(timings[1]);
    std::printf("Training DAG %u nodes, intra-barriers %llu -> %llu (-%.1f%%), "
                "median %.2f -> %.2f us/launch incl sync (%+.1f%% time)\n",
                7 * layers + tensors, (unsigned long long)barriers[0], (unsigned long long)barriers[1],
                100.0 * (1 - double(barriers[1]) / barriers[0]), control, candidate,
                100.0 * (candidate / control - 1));
    for (auto instance : exec) OK(hipGraphExecDestroy(instance));
    OK(hipGraphDestroy(graph));
    OK(hipFree(data));
}

#endif

int main(int argc, char** argv) {
    const bool baseline = argc == 2 && !std::strcmp(argv[1], "--baseline");
    hipDeviceProp_t prop{};
    OK(hipGetDeviceProperties(&prop, 0));
    hipStream_t stream;
    OK(hipStreamCreate(&stream));
    uint32_t *tmp, *out;
    constexpr size_t bytes = 64 * sizeof(uint32_t);
    OK(hipMalloc(&tmp, bytes));
    OK(hipMallocManaged(&out, bytes));
    auto capture = [&](unsigned grid, unsigned delta) {
        hipGraph_t graph;
        OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        OK(hipMemsetAsync(tmp, 0, bytes, stream));
        for (unsigned i = 0; i < 298; ++i)
            add(stream, tmp, grid, delta + i, i % 2 == 0, i == 297);
        OK(hipMemcpyAsync(out, tmp, bytes, hipMemcpyDeviceToDevice, stream));
        OK(hipStreamEndCapture(stream, &graph));
        return graph;
    };
    auto check = [&](unsigned grid, unsigned delta) {
        OK(hipStreamSynchronize(stream));
        for (unsigned i = 0; i < 64; ++i)
            CHECK(out[i] == (i < grid ? 298 * delta + 297 * 149 : 0));
    };
    hipGraphExec_t exec;
    auto graph = capture(1, 2);
    OK(hipGraphInstantiate(&exec, graph));
    OK(hipMemsetAsync(tmp, 123, bytes, stream));
    auto start = aurora::submitted();
    OK(hipGraphLaunch(exec, stream));
    OK(hipGraphLaunch(exec, stream));
    CHECK(aurora::submitted() - start == (baseline ? 600 : 2));
    check(1, 2);

    // Grow the slab outside this executable and replay the old spill node.
    add(stream, tmp, 64, 1, false, true);
    OK(hipGraphLaunch(exec, stream));
    check(1, 2);
    auto updated = capture(4, 7);
    hipGraphExecUpdateResult result;
    hipGraphNode_t error;
    OK(hipGraphLaunch(exec, stream));
    OK(hipGraphExecUpdate(exec, updated, &error, &result));
    CHECK(result == hipGraphExecUpdateSuccess && !error);
    OK(hipGraphLaunch(exec, stream));
    OK(hipGraphExecDestroy(exec));
    OK(hipGraphDestroy(graph));
    OK(hipGraphDestroy(updated));
    check(4, 7);

    // A host node forces ordinary replay. A compiled graph queued behind
    // it must still see the callback's coherent write.
    hipGraphExec_t host;
    OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    add(stream, out, 1, 3, false);
    OK(hipLaunchHostFunc(stream, [](void* p) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        *static_cast<uint32_t*>(p) *= 2;
    }, out));
    OK(hipStreamEndCapture(stream, &graph));
    OK(hipGraphInstantiate(&host, graph));
    OK(hipGraphDestroy(graph));
    OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    for (unsigned i = 0; i < 300; ++i) add(stream, out, 1, 1, i % 3 == 0);
    OK(hipStreamEndCapture(stream, &graph));
    OK(hipGraphInstantiate(&exec, graph));
    OK(hipGraphDestroy(graph));
    // Evict both pipelines from the 64-entry LRU while the executable
    // still needs them. Repeated asynchronous launches cross the fence cap.
    out[0] = 0;
    OK(hipGraphLaunch(exec, stream));
    for (unsigned block = 2; block <= 70; ++block)
        add(stream, out, 1, 1, false, false, block);
    for (int i = 0; i < 40; ++i) OK(hipGraphLaunch(exec, stream));
    OK(hipStreamSynchronize(stream));
    CHECK(out[0] == 41 * 300 + 69);
    out[0] = 11;
    OK(hipGraphLaunch(host, stream));
    OK(hipGraphLaunch(exec, stream));
    OK(hipStreamSynchronize(stream));
    CHECK(out[0] == 328);
    OK(hipGraphExecDestroy(host));

    // Measure a full host round trip, as when consuming logits each step.
    for (int i = 0; i < 10; ++i) {
        OK(hipGraphLaunch(exec, stream));
        OK(hipStreamSynchronize(stream));
    }
    out[0] = 0;
    start = aurora::submitted();
    using Clock = std::chrono::steady_clock;
    Clock::duration launchTime{};
    auto begin = Clock::now();
    for (int i = 0; i < 100; ++i) {
        auto issued = Clock::now();
        OK(hipGraphLaunch(exec, stream));
        launchTime += Clock::now() - issued;
        OK(hipStreamSynchronize(stream));
    }
    double us = std::chrono::duration<double, std::micro>(Clock::now() - begin).count();
    CHECK(out[0] == 30000);
    CHECK(aurora::submitted() - start == (baseline ? 30000 : 100));
    double issueUs = std::chrono::duration<double, std::micro>(launchTime).count();
    std::printf("%s %s 300 nodes x 100 launches %.3f ms total %.3f us/launch incl sync "
                "%.3f us/launch host call\n",
                prop.name, baseline ? "baseline" : "compiled", us / 1000, us / 100, issueUs / 100);

    OK(hipFree(out));
    CHECK(hipGraphLaunch(exec, stream) == hipErrorInvalidDevicePointer);
    OK(hipGraphExecDestroy(exec));
    OK(hipFree(tmp));

    // The same pool address can name a new generation while the old
    // executable still retains a command buffer with the old bindings.
    hipMemPool_t pool;
    OK(hipDeviceGetDefaultMemPool(&pool, 0));
    uint64_t threshold = 1 << 20;
    OK(hipMemPoolSetAttribute(pool, hipMemPoolAttrReleaseThreshold, &threshold));
    OK(hipMallocAsync(&tmp, bytes, stream));
    OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    OK(hipMemsetAsync(tmp, 0, bytes, stream));
    add(stream, tmp, 1, 1, true);
    OK(hipStreamEndCapture(stream, &graph));
    OK(hipGraphInstantiate(&exec, graph));
    OK(hipGraphDestroy(graph));
    OK(hipGraphLaunch(exec, stream));
    OK(hipFreeAsync(tmp, stream));
    CHECK(hipGraphLaunch(exec, stream) == hipErrorInvalidDevicePointer);
    OK(hipStreamSynchronize(stream));
    uint32_t* reused;
    OK(hipMallocAsync(&reused, bytes, stream));
    CHECK(reused == tmp);
    CHECK(hipGraphLaunch(exec, stream) == hipErrorInvalidDevicePointer);
    OK(hipGraphExecDestroy(exec));
    OK(hipFreeAsync(reused, stream));
    OK(hipStreamSynchronize(stream));
#ifndef GRAPH_LEGACY_RUNTIME
    if (!baseline) {
        checkUnits();
        CHECK(!unsetenv("AURORA_HIP_GRAPH_WAVEFRONT_BARRIERS"));
        checkDiamond(stream);
        checkStreams(stream);
        benchmarkWaves(stream);
    }
#endif
    OK(hipStreamDestroy(stream));
}
#endif
