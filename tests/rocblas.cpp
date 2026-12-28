// Aurora adapter validation, including explicit conversion of unsupported
// modes. These checks do not depend on an AMD rocBLAS installation.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <rocblas/rocblas.h>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr);                         \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (false)

int main() {
    static_assert(sizeof(rocblas_int) == 4 && sizeof(rocblas_stride) == 8);
    constexpr auto ok = rocblas_status_success;
    constexpr auto badPtr = rocblas_status_invalid_pointer;
    constexpr auto badSize = rocblas_status_invalid_size;
    constexpr auto badValue = rocblas_status_invalid_value;
    constexpr auto op = rocblas_operation_none;
    constexpr auto trans = rocblas_operation_transpose;
    constexpr auto unknown = static_cast<rocblas_operation>(-1);
    CHECK(rocblas_create_handle(nullptr) == badPtr);
    CHECK(rocblas_destroy_handle(nullptr) == rocblas_status_invalid_handle);
    CHECK(rocblas_set_stream(nullptr, nullptr) == rocblas_status_invalid_handle);
    CHECK(rocblas_get_pointer_mode(nullptr, nullptr) == rocblas_status_invalid_handle);
    CHECK(std::strcmp(rocblas_status_to_string(badSize), "rocblas_status_invalid_size") == 0);
    CHECK(std::strcmp(rocblas_status_to_string(static_cast<rocblas_status>(-1)),
                      "rocblas_status_unknown") == 0);
    rocblas_handle h{};
    CHECK(rocblas_create_handle(&h) == ok);
    hipStream_t stream{}, active{};
    CHECK(rocblas_get_stream(h, &active) == ok && !active);
    CHECK(rocblas_get_stream(h, nullptr) == badPtr);
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    CHECK(rocblas_set_stream(h, stream) == ok);
    CHECK(rocblas_get_stream(h, &active) == ok && active == stream);
    rocblas_pointer_mode mode{};
    CHECK(rocblas_get_pointer_mode(h, nullptr) == badPtr);
    CHECK(rocblas_get_pointer_mode(h, &mode) == ok && mode == rocblas_pointer_mode_host);
    CHECK(rocblas_set_pointer_mode(h, rocblas_pointer_mode_device) == ok);
    CHECK(rocblas_set_pointer_mode(h, static_cast<rocblas_pointer_mode>(2)) == badValue);
    CHECK(rocblas_get_pointer_mode(h, &mode) == ok && mode == rocblas_pointer_mode_device);
    CHECK(rocblas_set_pointer_mode(h, rocblas_pointer_mode_host) == ok);
    float one = 1, zero = 0;
    CHECK(rocblas_scopy(h, 1, nullptr, 1, nullptr, 1) == badPtr);
    CHECK(rocblas_sdot(h, 1, nullptr, 0, nullptr, 1, nullptr) == badSize);
    CHECK(rocblas_sswap(h, 1, nullptr, 1, nullptr, 0) == badSize);
    CHECK(rocblas_sscal(h, 1, nullptr, nullptr, 1) == badPtr);
    CHECK(rocblas_saxpy(h, 1, nullptr, nullptr, 1, nullptr, 1) == badPtr);
    CHECK(rocblas_sasum(h, 0, nullptr, 1, nullptr) == badPtr);
    CHECK(rocblas_snrm2(h, 0, nullptr, 1, nullptr) == badPtr);
    CHECK(rocblas_sger(h, -1, 2, &one, nullptr, 1, nullptr, 1, nullptr, 2) == badSize);
    CHECK(rocblas_sgemv(h, unknown, 1, 1, &one, nullptr, 1, nullptr, 1, &zero, nullptr, 1) ==
          badValue);
    CHECK(rocblas_sgemv(h, trans, 2, 3, &one, nullptr, 1, nullptr, 1, &zero, nullptr, 1) ==
          badSize);
    CHECK(rocblas_sgeam(h, op, unknown, 2, 3, &one, nullptr, 2, &zero, nullptr, 3, nullptr, 2) ==
          badValue);
    CHECK(rocblas_sgeam(h, trans, op, 2, 3, &one, nullptr, 2, &zero, nullptr, 2, nullptr, 2) ==
          badSize);
    CHECK(rocblas_sgemm(h, op, unknown, 2, 3, 2, &one, nullptr, 2, nullptr, 2, &zero, nullptr, 2) ==
          badValue);
    CHECK(rocblas_sgemm(h, op, trans, 2, 3, 2, &one, nullptr, 2, nullptr, 2, &zero, nullptr, 2) ==
          badSize);
    CHECK(rocblas_sgemm(h, op, op, 2, 3, 2, &one, nullptr, 2, nullptr, 2, &zero, nullptr, 2) ==
          badPtr);
    CHECK(rocblas_sgemm_strided_batched(h, op, op, 2, 3, 2, &one, nullptr, 2, 0, nullptr, 2, 6,
                                        &zero, nullptr, 2, 5, 2) == badSize);
    CHECK(rocblas_sgemm_strided_batched(h, op, op, 2, 3, 2, &one, nullptr, 2, 0, nullptr, 2, 6,
                                        &zero, nullptr, 2, 6, -1) == badSize);
    CHECK(rocblas_sgemm(h, op, op, 0, 3, 2, nullptr, nullptr, 1, nullptr, 2, nullptr, nullptr, 1) ==
          ok);
    CHECK(rocblas_destroy_handle(h) == ok);
    CHECK(hipStreamDestroy(stream) == hipSuccess);
    std::puts("rocBLAS source adapter validation passed");
}
