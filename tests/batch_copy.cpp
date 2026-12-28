// Independent scattered copies and padded planes, with guards around every row.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
#define OK(x) CHECK((x) == hipSuccess)

int main() {
    constexpr size_t bytes = 65536, copies = 257;
    unsigned char *a{}, *b{};
    hipStream_t stream{};
    OK(hipStreamCreate(&stream));
    OK(hipMallocManaged(&a, bytes));
    OK(hipMallocManaged(&b, bytes));
    std::vector<unsigned char> expected(bytes, 0xcc);
    std::memset(b, 0xcc, bytes);
    for (size_t i = 0; i < bytes; ++i) a[i] = (i * 37 + i / 127) % 251;
    void* src[copies], *dst[copies];
    size_t sizes[copies], failed = SIZE_MAX;
    for (size_t i = 0; i < copies; ++i) {
        size_t pos = ((i * 97) % copies) * 128 + 4;
        src[i] = a + i * 128 + 8;
        dst[i] = b + pos;
        sizes[i] = (i % 27 + 1) * 4;
        std::memcpy(expected.data() + pos, src[i], sizes[i]);
    }
    OK(hipMemcpyBatchAsync(dst, src, sizes, copies, nullptr, nullptr, 0, &failed, stream));
    OK(hipStreamSynchronize(stream));
    CHECK(!std::memcmp(b, expected.data(), bytes));

    hipMemcpy3DBatchOp ops[3]{};
    for (size_t i = 0; i < 3; ++i) {
        auto& op = ops[i];
        const size_t base = 36000 + i * 9000;
        op.src.type = op.dst.type = hipMemcpyOperandTypePointer;
        op.src.op.ptr = {a + base, 80, 12, {hipMemLocationTypeDevice, 0}};
        op.dst.op.ptr = {b + base, 96, 13, {hipMemLocationTypeDevice, 0}};
        op.extent = {32 + i * 8, 9, 7};
        op.srcAccessOrder = hipMemcpySrcAccessOrderStream;
        for (size_t z = 0; z < 7; ++z)
            for (size_t y = 0; y < 9; ++y)
                std::memcpy(expected.data() + base + (z * 13 + y) * 96,
                            a + base + (z * 12 + y) * 80, op.extent.width);
    }
    OK(hipMemcpy3DBatchAsync(3, ops, &failed, 0, stream));
    OK(hipStreamSynchronize(stream));
    CHECK(!std::memcmp(b, expected.data(), bytes));
#ifndef __HIP_PLATFORM_AMD__
    // A later invalid element cannot leave a partially modified result.
    std::memset(b, 0x91, bytes);
    sizes[copies - 1] = bytes;
    CHECK(hipMemcpyBatchAsync(dst, src, sizes, copies, nullptr, nullptr, 0, &failed, stream)
          == hipErrorInvalidValue);
    CHECK(failed == copies - 1);
    sizes[copies - 1] = ((copies - 1) % 27 + 1) * 4;
    ops[2].dst.op.ptr.layerHeight = SIZE_MAX;
    CHECK(hipMemcpy3DBatchAsync(3, ops, &failed, 0, stream) == hipErrorInvalidValue);
    CHECK(failed == 2);
    ops[2].dst.op.ptr.layerHeight = 13;
    OK(hipStreamSynchronize(stream));
    CHECK(std::all_of(b, b + bytes, [](unsigned char x) { return x == 0x91; }));

    // Mixed pageable and mapped inputs must be complete by return.
    unsigned char page[37]{}, result[37]{};
    for (unsigned i = 0; i < sizeof(page); ++i) page[i] = i + 17;
    void* ms[] = {page, a + 3};
    void* md[] = {b + 5, result};
    size_t lengths[] = {sizeof(page), sizeof(result)}, groups[] = {0, 1};
    hipMemcpyAttributes attrs[2]{};
    attrs[0].srcAccessOrder = hipMemcpySrcAccessOrderDuringApiCall;
    attrs[1].srcAccessOrder = hipMemcpySrcAccessOrderAny;
    OK(hipMemcpyBatchAsync(md, ms, lengths, 2, attrs, groups, 2, &failed, stream));
    CHECK(!std::memcmp(page, b + 5, sizeof(page)) && !std::memcmp(result, a + 3, sizeof(result)));
    attrs[1].flags = hipMemcpyFlagExtOpSwap;
    CHECK(hipMemcpyBatchAsync(md, ms, lengths, 2, attrs, groups, 2, &failed, stream)
          == hipErrorNotSupported);
    CHECK(failed == 1);
    attrs[1].flags = 0;
    attrs[0].srcAccessOrder = hipMemcpySrcAccessOrderStream;
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    OK(hipMemcpyBatchAsync(dst, src, sizes, 2, attrs, groups, 2, &failed, stream));
    OK(hipMemcpy3DBatchAsync(3, ops, &failed, 0, stream));
    OK(hipStreamEndCapture(stream, &graph));
    hipGraphNode_t nodes[5]{};
    size_t count = 5;
    OK(hipGraphGetNodes(graph, nodes, &count));
    CHECK(count == 5);
    hipMemcpy3DParms params{};
    OK(hipGraphMemcpyNodeGetParams(nodes[4], &params));
    CHECK(params.srcPtr.pitch == 80 && params.dstPtr.ysize == 13 && params.extent.depth == 7);
    OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    OK(hipGraphDestroy(graph));
    src[0] = nullptr;
    ops[2].src.op.ptr.ptr = nullptr;
    for (int replay = 0; replay < 3; ++replay) {
        std::memset(a, 43 + replay, bytes);
        std::memset(b, 0, bytes);
        OK(hipGraphLaunch(exec, stream));
        OK(hipStreamSynchronize(stream));
        CHECK(b[4] == 43 + replay && b[8] == 0);
        CHECK(b[54000 + 6 * 13 * 96 + 8 * 96 + 47] == 43 + replay);
        CHECK(b[54000 + 6 * 13 * 96 + 8 * 96 + 48] == 0);
    }
    OK(hipGraphExecDestroy(exec));
#endif
    OK(hipFree(a));
    OK(hipFree(b));
    OK(hipStreamDestroy(stream));
    std::puts("HIP batched copies passed 257 scattered spans and three padded volumes");
}
