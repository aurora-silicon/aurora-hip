#pragma once

#include <hip/hip_runtime.h>
#include <rocprim/config.hpp>

#include <iterator>
#include <type_traits>

namespace rocprim {
namespace detail {
enum class RadixKey : unsigned { u32, i32, fp32 };
hipError_t radixSort(void* temporary, size_t& bytes, const void* keysInput, void* keysOutput,
                     const void* valuesInput, void* valuesOutput, bool pairs, RadixKey keyKind,
                     bool descending, size_t size, unsigned beginBit, unsigned endBit,
                     hipStream_t stream, bool debug);

template <class Config, class Input, class Output, class Size, class Key>
constexpr RadixKey checkRadix() {
    static_assert(std::is_same_v<Config, default_config>, "only default_config is supported");
    static_assert(std::is_integral_v<Size>, "radix sort size must be an integer");
    static_assert(std::is_same_v<Key, int> || std::is_same_v<Key, unsigned> ||
                      std::is_same_v<Key, float>,
                  "radix sort requires int, unsigned or float keys");
    static_assert((std::is_same_v<Input, Key*> || std::is_same_v<Input, const Key*>) &&
                      std::is_same_v<Output, Key*>,
                  "radix sort requires matching key pointers");
    return std::is_same_v<Key, float> ? RadixKey::fp32
           : std::is_signed_v<Key>    ? RadixKey::i32
                                      : RadixKey::u32;
}
template <class ValuesInputIterator, class ValuesOutputIterator> constexpr void checkRadixValues() {
    using Value = std::remove_pointer_t<ValuesOutputIterator>;
    static_assert(std::is_same_v<Value, int> || std::is_same_v<Value, unsigned> ||
                      std::is_same_v<Value, float>,
                  "radix sort pairs require int, unsigned or float values");
    static_assert((std::is_same_v<ValuesInputIterator, Value*> ||
                   std::is_same_v<ValuesInputIterator, const Value*>) &&
                      std::is_same_v<ValuesOutputIterator, Value*>,
                  "radix sort pairs require matching value pointers");
}
} // namespace detail

template <class Config = default_config, class KeysInputIterator, class KeysOutputIterator,
          class Size, class Key = typename std::iterator_traits<KeysInputIterator>::value_type>
inline hipError_t radix_sort_keys(void* temporary_storage, size_t& storage_size,
                                  KeysInputIterator keys_input, KeysOutputIterator keys_output,
                                  Size size, unsigned int begin_bit = 0,
                                  unsigned int end_bit = 8 * sizeof(Key),
                                  hipStream_t stream = nullptr, bool debug_synchronous = false) {
    constexpr auto kind =
        detail::checkRadix<Config, KeysInputIterator, KeysOutputIterator, Size, Key>();
    return detail::radixSort(temporary_storage, storage_size, keys_input, keys_output, nullptr,
                             nullptr, false, kind, false, size, begin_bit, end_bit, stream,
                             debug_synchronous);
}

template <class Config = default_config, class KeysInputIterator, class KeysOutputIterator,
          class ValuesInputIterator, class ValuesOutputIterator, class Size,
          class Key = typename std::iterator_traits<KeysInputIterator>::value_type>
inline hipError_t
radix_sort_pairs(void* temporary_storage, size_t& storage_size, KeysInputIterator keys_input,
                 KeysOutputIterator keys_output, ValuesInputIterator values_input,
                 ValuesOutputIterator values_output, Size size, unsigned int begin_bit = 0,
                 unsigned int end_bit = 8 * sizeof(Key), hipStream_t stream = nullptr,
                 bool debug_synchronous = false) {
    constexpr auto kind =
        detail::checkRadix<Config, KeysInputIterator, KeysOutputIterator, Size, Key>();
    detail::checkRadixValues<ValuesInputIterator, ValuesOutputIterator>();
    return detail::radixSort(temporary_storage, storage_size, keys_input, keys_output, values_input,
                             values_output, true, kind, false, size, begin_bit, end_bit, stream,
                             debug_synchronous);
}

template <class Config = default_config, class KeysInputIterator, class KeysOutputIterator,
          class Size, class Key = typename std::iterator_traits<KeysInputIterator>::value_type>
inline hipError_t
radix_sort_keys_desc(void* temporary_storage, size_t& storage_size, KeysInputIterator keys_input,
                     KeysOutputIterator keys_output, Size size, unsigned int begin_bit = 0,
                     unsigned int end_bit = 8 * sizeof(Key), hipStream_t stream = nullptr,
                     bool debug_synchronous = false) {
    constexpr auto kind =
        detail::checkRadix<Config, KeysInputIterator, KeysOutputIterator, Size, Key>();
    return detail::radixSort(temporary_storage, storage_size, keys_input, keys_output, nullptr,
                             nullptr, false, kind, true, size, begin_bit, end_bit, stream,
                             debug_synchronous);
}

template <class Config = default_config, class KeysInputIterator, class KeysOutputIterator,
          class ValuesInputIterator, class ValuesOutputIterator, class Size,
          class Key = typename std::iterator_traits<KeysInputIterator>::value_type>
inline hipError_t
radix_sort_pairs_desc(void* temporary_storage, size_t& storage_size, KeysInputIterator keys_input,
                      KeysOutputIterator keys_output, ValuesInputIterator values_input,
                      ValuesOutputIterator values_output, Size size, unsigned int begin_bit = 0,
                      unsigned int end_bit = 8 * sizeof(Key), hipStream_t stream = nullptr,
                      bool debug_synchronous = false) {
    constexpr auto kind =
        detail::checkRadix<Config, KeysInputIterator, KeysOutputIterator, Size, Key>();
    detail::checkRadixValues<ValuesInputIterator, ValuesOutputIterator>();
    return detail::radixSort(temporary_storage, storage_size, keys_input, keys_output, values_input,
                             values_output, true, kind, true, size, begin_bit, end_bit, stream,
                             debug_synchronous);
}
} // namespace rocprim
