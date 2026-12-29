// Standalone test, run from the project root after a static Release build.
// glslc -fshader-stage=compute -std=460core --target-env=vulkan1.2 -DGRAPH_SHADER -mfmt=c tests/graph_perf.cpp -o build/graph_direct.inc
// glslc -fshader-stage=compute -std=460core --target-env=vulkan1.2 -DGRAPH_SHADER -DINDIRECT -mfmt=c tests/graph_perf.cpp -o build/graph_indirect.inc
// c++ -O3 -std=c++17 -Iinclude -Ibuild tests/graph_perf.cpp build/libaurora_hip.a -lvulkan -pthread -o build/graph_perf
// Pass --baseline when testing the pre-compilation runtime.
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
    Data(pc.args.dst).v[gl_WorkGroupID.x] += pc.args.delta;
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
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    OK(hipStreamDestroy(stream));
}
#endif
