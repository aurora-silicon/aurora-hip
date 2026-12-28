// Search a database of signed four-bit vectors. Pack each row once and
// compare every GPU score to an independent unpacked CPU dot product.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
#define OK(x) CHECK((x) == hipSuccess)

__global__ void similarity(const int* database, const int* queries, int* scores,
                           unsigned rows, unsigned words) {
    unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    unsigned q = blockIdx.y;
    int total = 0;
    for (unsigned j = 0u; j < words; ++j)
        total = amd_mixed_dot(database[row * words + j], queries[q * words + j], total, false);
    scores[q * rows + row] = total;
}

constexpr unsigned rows = 1031, queries = 11, dims = 259, words = (dims + 7) / 8;

static void pack(const signed char* input, int* packed) {
    for (unsigned j = 0; j < words; ++j) {
        unsigned value = 0;
        for (unsigned lane = 0; lane < 8 && 8 * j + lane < dims; ++lane)
            value |= (unsigned(input[8 * j + lane]) & 15u) << (4 * lane);
        packed[j] = int(value);
    }
}

int main() {
    std::vector<signed char> database(rows * dims), query(queries * dims);
    unsigned seed = 77291;
    for (auto& element : database) {
        seed = seed * 1664525u + 1013904223u;
        element = int(seed >> 28) - 8;
    }
    int *db{}, *q{}, *output{};
    constexpr size_t dbBytes = rows * words * sizeof(int);
    constexpr size_t queryBytes = queries * words * sizeof(int);
    constexpr size_t resultBytes = rows * queries * sizeof(int);
    OK(hipMallocManaged(&db, dbBytes));
    OK(hipMallocManaged(&q, queryBytes));
    OK(hipMallocManaged(&output, resultBytes));
    for (unsigned r = 0; r < rows; ++r) pack(database.data() + r * dims, db + r * words);
    hipStream_t stream{};
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    OK(hipStreamCreate(&stream));
    OK(hipMemAdvise(db, dbBytes, hipMemAdviseSetReadMostly, 0));
    OK(hipMemPrefetchAsync(db, dbBytes, 0, stream));
    OK(hipStreamSynchronize(stream));
    OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    similarity<<<dim3((rows + 63) / 64, queries), 64, 0, stream>>>(db, q, output, rows, words);
    OK(hipStreamEndCapture(stream, &graph));
    OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    OK(hipGraphDestroy(graph));
    constexpr unsigned frames = 5;
    for (unsigned frame = 0; frame < frames; ++frame) {
        unsigned target[queries];
        for (unsigned i = 0; i < queries; ++i) {
            target[i] = (frame * 137 + i * 89) % rows;
            auto src = database.data() + target[i] * dims;
            auto dst = query.data() + i * dims;
            std::copy_n(src, dims, dst);
            for (unsigned j = i; j < dims; j += 19) dst[j] = 0;
            pack(dst, q + i * words);
        }
        OK(hipMemPrefetchAsync(q, queryBytes, 0, stream));
        OK(hipGraphLaunch(exec, stream));
        OK(hipMemPrefetchAsync(output, resultBytes, hipCpuDeviceId, stream));
        OK(hipStreamSynchronize(stream));
        for (unsigned i = 0; i < queries; ++i) {
            auto scores = output + i * rows;
            for (unsigned r = 0; r < rows; ++r) {
                int expected = 0;
                for (unsigned j = 0; j < dims; ++j)
                    expected += query[i * dims + j] * database[r * dims + j];
                CHECK(scores[r] == expected);
            }
            CHECK(std::max_element(scores, scores + rows) == scores + target[i]);
        }
    }
    OK(hipGraphExecDestroy(exec));
    OK(hipStreamDestroy(stream));
    OK(hipFree(output));
    OK(hipFree(q));
    OK(hipFree(db));
    std::printf("INT4 search, %u exact scores, %u correct matches in %u dimensions\n",
                frames * queries * rows, frames * queries, dims);
}
