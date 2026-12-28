#pragma once

#include <hip/hip_runtime.h>
#include <rocprim/config.hpp>
#include <rocprim/functional.hpp>
#include <type_traits>

namespace rocprim {
namespace detail {
enum class Reduction : unsigned { sum, minimum, maximum };

template <class T>
hipError_t reduceLevels(void* temporary, size_t& bytes, const T* input, T* output, T initial,
                        bool useInitial, size_t size, Reduction op, hipStream_t stream, bool debug);

template <class Config, class Input, class Output, class Op> constexpr Reduction reduction() {
    using T = std::remove_pointer_t<Output>;
    static_assert(std::is_same_v<Config, default_config>, "only default_config is supported");
    static_assert(std::is_same_v<Output, int*> || std::is_same_v<Output, unsigned*> ||
                      std::is_same_v<Output, float*>,
                  "reduce requires int, unsigned or float output");
    static_assert(std::is_same_v<Input, T*> || std::is_same_v<Input, const T*>,
                  "reduce requires matching input and output elements");
    if constexpr (std::is_same_v<Op, minimum<T>> || std::is_same_v<Op, minimum<>>)
        return Reduction::minimum;
    else if constexpr (std::is_same_v<Op, maximum<T>> || std::is_same_v<Op, maximum<>>)
        return Reduction::maximum;
    else {
        static_assert(std::is_same_v<Op, plus<T>> || std::is_same_v<Op, plus<>>,
                      "reduce supports rocprim::plus, minimum and maximum");
        return Reduction::sum;
    }
}
} // namespace detail

template <class Config = default_config, class Input, class Output, class Init,
          class Op = plus<std::remove_pointer_t<Output>>>
inline hipError_t reduce(void* temporary_storage, size_t& storage_size, Input input, Output output,
                         Init initial_value, size_t size, Op = {}, hipStream_t stream = nullptr,
                         bool debug_synchronous = false) {
    using T = std::remove_pointer_t<Output>;
    constexpr auto op = detail::reduction<Config, Input, Output, Op>();
    return detail::reduceLevels<T>(temporary_storage, storage_size, input, output,
                                   static_cast<T>(initial_value), true, size, op, stream,
                                   debug_synchronous);
}

// An integer in the operator position belongs to the (initial, size) overload.
template <class Config = default_config, class Input, class Output,
          class Op = plus<std::remove_pointer_t<Output>>,
          std::enable_if_t<!std::is_integral_v<Op>, int> = 0>
inline hipError_t reduce(void* temporary_storage, size_t& storage_size, Input input, Output output,
                         size_t size, Op = {}, hipStream_t stream = nullptr,
                         bool debug_synchronous = false) {
    using T = std::remove_pointer_t<Output>;
    constexpr auto op = detail::reduction<Config, Input, Output, Op>();
    return detail::reduceLevels<T>(temporary_storage, storage_size, input, output, T{}, false, size,
                                   op, stream, debug_synchronous);
}
} // namespace rocprim
