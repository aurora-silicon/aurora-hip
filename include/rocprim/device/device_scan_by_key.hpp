#pragma once

#include <hip/hip_runtime.h>
#include <rocprim/config.hpp>
#include <rocprim/functional.hpp>

#include <cstring>
#include <iterator>
#include <type_traits>

namespace rocprim {
namespace detail {
hipError_t scanKeys(void* temporary, size_t& bytes, const void* keys, const void* input,
                    void* output, size_t size, unsigned initial, bool exclusive, bool floating,
                    hipStream_t stream, bool debug);

template <class Config, class Acc, class Keys, class Input, class Output, class Op, class Compare>
constexpr void checkScanKeys() {
    using K = typename std::iterator_traits<Keys>::value_type;
    using T = typename std::iterator_traits<Input>::value_type;
    static_assert(std::is_same_v<Config, default_config>, "only default_config is supported");
    static_assert((std::is_same_v<K, int> || std::is_same_v<K, unsigned>) &&
                      (std::is_same_v<Keys, K*> || std::is_same_v<Keys, const K*>),
                  "scan by key requires int or unsigned keys");
    static_assert(
        (std::is_same_v<T, int> || std::is_same_v<T, unsigned> || std::is_same_v<T, float>) &&
            (std::is_same_v<Input, T*> || std::is_same_v<Input, const T*>) &&
            std::is_same_v<Output, T*> && std::is_same_v<Acc, T>,
        "scan by key requires matching int, unsigned or float values and accumulator");
    static_assert(std::is_same_v<Op, plus<T>> || std::is_same_v<Op, plus<>>,
                  "scan by key supports rocprim::plus");
    static_assert(std::is_same_v<Compare, equal_to<K>> || std::is_same_v<Compare, equal_to<>>,
                  "scan by key supports rocprim::equal_to");
}
} // namespace detail

template <class Config = default_config, class Keys, class Input, class Output,
          class Op = plus<typename std::iterator_traits<Input>::value_type>,
          class Compare = equal_to<typename std::iterator_traits<Keys>::value_type>,
          class Acc = typename std::iterator_traits<Input>::value_type>
inline hipError_t
inclusive_scan_by_key(void* temporary_storage, size_t& storage_size, Keys keys_input,
                      Input values_input, Output values_output, size_t size, Op = {}, Compare = {},
                      hipStream_t stream = nullptr, bool debug_synchronous = false) {
    detail::checkScanKeys<Config, Acc, Keys, Input, Output, Op, Compare>();
    return detail::scanKeys(temporary_storage, storage_size, keys_input, values_input,
                            values_output, size, 0, false, std::is_same_v<Acc, float>, stream,
                            debug_synchronous);
}

template <class Config = default_config, class Keys, class Input, class Output, class Initial,
          class Op = plus<typename std::iterator_traits<Input>::value_type>,
          class Compare = equal_to<typename std::iterator_traits<Keys>::value_type>,
          class Acc = typename std::iterator_traits<Input>::value_type>
inline hipError_t exclusive_scan_by_key(void* temporary_storage, size_t& storage_size,
                                        Keys keys_input, Input values_input, Output values_output,
                                        Initial initial_value, size_t size, Op = {}, Compare = {},
                                        hipStream_t stream = nullptr,
                                        bool debug_synchronous = false) {
    detail::checkScanKeys<Config, Acc, Keys, Input, Output, Op, Compare>();
    Acc value = static_cast<Acc>(initial_value);
    unsigned bits;
    static_assert(sizeof(value) == sizeof(bits));
    std::memcpy(&bits, &value, sizeof(bits));
    return detail::scanKeys(temporary_storage, storage_size, keys_input, values_input,
                            values_output, size, bits, true, std::is_same_v<Acc, float>, stream,
                            debug_synchronous);
}
} // namespace rocprim
