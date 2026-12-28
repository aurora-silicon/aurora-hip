#pragma once

#include <hip/hip_runtime.h>
#include <rocprim/config.hpp>
#include <type_traits>

namespace rocprim {
namespace detail {
hipError_t encodeRuns(void* temporary, size_t& bytes, const void* input, unsigned size, void* keys,
                      void* counts, size_t countBytes, void* total, size_t totalBytes,
                      hipStream_t stream, bool debug);

template <class Pointer>
constexpr bool runCountPointer =
    std::is_pointer_v<Pointer> &&
    (std::is_same_v<Pointer, int*> || std::is_same_v<Pointer, unsigned*> ||
     std::is_same_v<Pointer, long*> || std::is_same_v<Pointer, unsigned long*> ||
     std::is_same_v<Pointer, long long*> || std::is_same_v<Pointer, unsigned long long*>);
} // namespace detail

template <class Config = default_config, class InputIterator, class UniqueOutputIterator,
          class CountsOutputIterator, class RunsCountOutputIterator>
inline hipError_t
run_length_encode(void* temporary_storage, size_t& storage_size, InputIterator input,
                  unsigned int size, UniqueOutputIterator unique_output,
                  CountsOutputIterator counts_output, RunsCountOutputIterator runs_count_output,
                  hipStream_t stream = nullptr, bool debug_synchronous = false) {
    using Key = std::remove_pointer_t<UniqueOutputIterator>;
    static_assert(std::is_same_v<Config, default_config>, "only default_config is supported");
    static_assert(std::is_same_v<UniqueOutputIterator, int*> ||
                      std::is_same_v<UniqueOutputIterator, unsigned*>,
                  "run_length_encode requires int or unsigned keys");
    static_assert(std::is_same_v<InputIterator, Key*> || std::is_same_v<InputIterator, const Key*>,
                  "run_length_encode requires matching input and output keys");
    static_assert(detail::runCountPointer<CountsOutputIterator> &&
                      detail::runCountPointer<RunsCountOutputIterator>,
                  "run lengths and run count require writable 32-bit or 64-bit integer pointers");
    return detail::encodeRuns(temporary_storage, storage_size, input, size, unique_output,
                              counts_output, sizeof(*counts_output), runs_count_output,
                              sizeof(*runs_count_output), stream, debug_synchronous);
}
} // namespace rocprim
