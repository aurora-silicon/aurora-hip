#pragma once

#include <rocprim/device/device_run_length_encode.hpp>
#include <rocprim/device/device_scan_by_key.hpp>

namespace rocprim {
namespace detail {
hipError_t reduceKeys(void* temporary, size_t& bytes, const void* keys, const void* input,
                      size_t size, void* unique, void* aggregates, void* total, size_t totalBytes,
                      bool floating, hipStream_t stream, bool debug);
} // namespace detail

template <class Config = default_config, class Keys, class Input, class Unique, class Output,
          class Count, class Op = plus<typename std::iterator_traits<Input>::value_type>,
          class Compare = equal_to<typename std::iterator_traits<Keys>::value_type>>
inline hipError_t reduce_by_key(void* temporary_storage, size_t& storage_size, Keys keys_input,
                                Input values_input, size_t size, Unique unique_output,
                                Output aggregates_output, Count unique_count_output, Op = {},
                                Compare = {}, hipStream_t stream = nullptr,
                                bool debug_synchronous = false) {
    using T = typename std::iterator_traits<Input>::value_type;
    using K = typename std::iterator_traits<Keys>::value_type;
    detail::checkScanKeys<Config, T, Keys, Input, Output, Op, Compare>();
    static_assert(std::is_same_v<Unique, K*>,
                  "reduce_by_key requires matching key input and output");
    static_assert(detail::runCountPointer<Count>,
                  "reduce_by_key requires a writable 32-bit or 64-bit integer count");
    return detail::reduceKeys(temporary_storage, storage_size, keys_input, values_input, size,
                              unique_output, aggregates_output, unique_count_output,
                              sizeof(*unique_count_output), std::is_same_v<T, float>, stream,
                              debug_synchronous);
}
} // namespace rocprim
