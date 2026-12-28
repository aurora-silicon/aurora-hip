#pragma once

#include <hip/hip_runtime.h>
#include <rocprim/config.hpp>
#include <rocprim/device/device_run_length_encode.hpp>
#include <rocprim/functional.hpp>
#include <type_traits>

namespace rocprim {
namespace detail {
hipError_t selectFlags(void* temporary, size_t& bytes, const void* input, const void* flags,
                       void* output, void* selected, size_t countBytes, size_t size,
                       hipStream_t stream, bool debug);
} // namespace detail

template <class Config = default_config, class InputIterator, class FlagIterator,
          class OutputIterator, class SelectedCountOutputIterator, bool UsingOrderedBlockId = false>
inline hipError_t select(void* temporary_storage, size_t& storage_size, InputIterator input,
                         FlagIterator flags, OutputIterator output,
                         SelectedCountOutputIterator selected_count_output, size_t size,
                         hipStream_t stream = nullptr, bool debug_synchronous = false) {
    using T = std::remove_pointer_t<OutputIterator>;
    using F = std::remove_const_t<std::remove_pointer_t<FlagIterator>>;
    using Count = std::remove_pointer_t<SelectedCountOutputIterator>;
    static_assert(std::is_same_v<Config, default_config>, "only default_config is supported");
    static_assert(std::is_same_v<OutputIterator, int*> ||
                      std::is_same_v<OutputIterator, unsigned*> ||
                      std::is_same_v<OutputIterator, float*>,
                  "select requires int, unsigned or float output");
    static_assert(std::is_same_v<InputIterator, T*> || std::is_same_v<InputIterator, const T*>,
                  "select requires matching input and output elements");
    static_assert(std::is_pointer_v<FlagIterator> &&
                      (std::is_same_v<F, int> || std::is_same_v<F, unsigned>),
                  "select requires int or unsigned flags");
    static_assert(std::is_pointer_v<SelectedCountOutputIterator> && std::is_integral_v<Count> &&
                      !std::is_const_v<Count> && (sizeof(Count) == 4 || sizeof(Count) == 8),
                  "select requires a writable 32-bit or 64-bit integer count pointer");
    return detail::selectFlags(temporary_storage, storage_size, input, flags, output,
                               selected_count_output, sizeof(Count), size, stream,
                               debug_synchronous);
}

template <class Config = default_config, class InputIterator, class OutputIterator,
          class UniqueCountOutputIterator,
          class EqualityOp = equal_to<std::remove_pointer_t<OutputIterator>>,
          bool UsingOrderedBlockId = false>
inline hipError_t unique(void* temporary_storage, size_t& storage_size, InputIterator input,
                         OutputIterator output, UniqueCountOutputIterator unique_count_output,
                         size_t size, EqualityOp = {}, hipStream_t stream = nullptr,
                         bool debug_synchronous = false) {
    using Key = std::remove_pointer_t<OutputIterator>;
    static_assert(std::is_same_v<Config, default_config>, "only default_config is supported");
    static_assert(std::is_same_v<OutputIterator, int*> || std::is_same_v<OutputIterator, unsigned*>,
                  "unique requires int or unsigned keys");
    static_assert(std::is_same_v<InputIterator, Key*> || std::is_same_v<InputIterator, const Key*>,
                  "unique requires matching input and output keys");
    static_assert(std::is_same_v<EqualityOp, equal_to<Key>> ||
                      std::is_same_v<EqualityOp, equal_to<>>,
                  "unique supports rocprim::equal_to");
    static_assert(detail::runCountPointer<UniqueCountOutputIterator>,
                  "unique requires a writable 32-bit or 64-bit count pointer");
    if (size > UINT32_MAX)
        return hipErrorInvalidValue;
    return detail::encodeRuns(temporary_storage, storage_size, input, static_cast<unsigned>(size),
                              output, nullptr, 0, unique_count_output, sizeof(*unique_count_output),
                              stream, debug_synchronous);
}
} // namespace rocprim
