// Capture records dispatches with a per-call stream. Metadata can be
// destroyed before replay, and the default stream stays independent.
#include <hip/hip_runtime.h>
#include <hip/hip_complex.h>
#include <rocfft/rocfft.h>
#include <cstdio>
#include <cstdint>
#include <cmath>
#define CHECK(call) do { if (!(call)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #call); return 1; } } while (false)

int main() {
    rocfft_plan plan{};
    size_t dims[]{4, 8, 2};
    auto make = [&](size_t rank, size_t batch, rocfft_precision precision) {
        return rocfft_plan_create(&plan, rocfft_placement_notinplace,
            rocfft_transform_type_complex_forward, precision, rank, dims, batch, nullptr);
    };
    CHECK(make(4, 1, rocfft_precision_single) == rocfft_status_invalid_dimensions);
    CHECK(make(3, SIZE_MAX, rocfft_precision_single) == rocfft_status_invalid_dimensions);
    CHECK(make(3, 1, rocfft_precision_double) == rocfft_status_invalid_arg_value);
    dims[1] = 0;
    CHECK(make(3, 1, rocfft_precision_single) == rocfft_status_invalid_dimensions);
    dims[1] = 8;
    CHECK(make(3, 1, rocfft_precision_single) == rocfft_status_success);
    rocfft_execution_info info{};
    CHECK(!rocfft_execution_info_create(&info));
    CHECK(rocfft_execution_info_set_work_buffer(info, nullptr, 1) == rocfft_status_invalid_work_buffer);
    hipStream_t stream{};
    CHECK(!hipStreamCreate(&stream));
    CHECK(!rocfft_execution_info_set_stream(info, stream));
    hipComplex *x{}, *y{};
    CHECK(!hipMallocManaged(&x, 64 * sizeof(*x)));
    CHECK(!hipMallocManaged(&y, 64 * sizeof(*y)));
    void* input[] = {x};
    void* output[] = {y};
    CHECK(rocfft_execute(plan, input, input, info) == rocfft_status_invalid_arg_value);
    CHECK(rocfft_execute(plan, input, nullptr, info) == rocfft_status_invalid_arg_value);
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    CHECK(!hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    CHECK(!rocfft_execute(plan, input, output, info));
    CHECK(!hipStreamEndCapture(stream, &graph));
    CHECK(!rocfft_plan_destroy(plan));
    CHECK(!rocfft_execution_info_destroy(info));
    CHECK(!hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CHECK(!hipGraphDestroy(graph));
    for (int pass = 1; pass <= 3; ++pass) {
        for (int i = 0; i < 64; ++i) x[i] = make_hipComplex(0, 0);
        x[32] = make_hipComplex(float(pass), float(-pass));
        CHECK(!hipGraphLaunch(exec, stream));
        CHECK(!hipStreamSynchronize(stream));
        for (int i = 0; i < 64; ++i) {
            float expect = i < 32 ? pass : -pass;
            CHECK(y[i].x == expect && y[i].y == -expect);
        }
    }
    CHECK(!hipGraphExecDestroy(exec));
    CHECK(!hipStreamDestroy(stream));
    CHECK(!hipFree(y));
    CHECK(!hipFree(x));
    std::puts("rocFFT plan validation and captured execution after plan destruction passed");
}
