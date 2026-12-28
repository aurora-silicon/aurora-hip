#pragma once

#include <hip/hip_runtime.h>
#include <rocprim/config.hpp>
#include <rocprim/functional.hpp>
#include <type_traits>

namespace rocprim {

namespace detail {
hipError_t scan(void* temporary, size_t& bytes, const void* input, void* output, size_t size,
                unsigned initial, bool inclusive, hipStream_t stream, bool debug);

hipError_t scanFloat(void* temporary, size_t& bytes, const float* input, float* output, size_t size,
                     float initial, bool inclusive, hipStream_t stream, bool debug);

template <class Config, class Input, class Output, class Op> constexpr void checkScan() {
    using T = std::remove_pointer_t<Output>;
    static_assert(std::is_same_v<Config, default_config>,
                  "only the default scan configuration is supported");
    static_assert(std::is_same_v<Output, int*> || std::is_same_v<Output, unsigned*> ||
                      std::is_same_v<Output, float*>,
                  "scan requires int, unsigned or float output storage");
    static_assert(std::is_same_v<Input, T*> || std::is_same_v<Input, const T*>,
                  "scan input and output must have the same element type");
    static_assert(std::is_same_v<Op, plus<T>> || std::is_same_v<Op, plus<>>,
                  "only rocprim::plus scans are supported");
}
} // namespace detail

template <class Config = default_config, class Input, class Output,
          class Op = plus<std::remove_pointer_t<Output>>>
inline hipError_t inclusive_scan(void* temporary_storage, size_t& storage_size, Input input,
                                 Output output, size_t size, Op = {}, hipStream_t stream = nullptr,
                                 bool debug_synchronous = false) {
    detail::checkScan<Config, Input, Output, Op>();
    if constexpr (std::is_same_v<Output, float*>)
        return detail::scanFloat(temporary_storage, storage_size, input, output, size, 0.0f, true,
                                 stream, debug_synchronous);
    else
        return detail::scan(temporary_storage, storage_size, input, output, size, 0, true, stream,
                            debug_synchronous);
}

template <class Config = default_config, class Input, class Output, class Init,
          class Op = plus<std::remove_pointer_t<Output>>>
inline hipError_t exclusive_scan(void* temporary_storage, size_t& storage_size, Input input,
                                 Output output, Init initial_value, size_t size, Op = {},
                                 hipStream_t stream = nullptr, bool debug_synchronous = false) {
    detail::checkScan<Config, Input, Output, Op>();
    if constexpr (std::is_same_v<Output, float*>) {
        static_assert(std::is_same_v<Init, float>, "float scan requires a float initial value");
        return detail::scanFloat(temporary_storage, storage_size, input, output, size,
                                 initial_value, false, stream, debug_synchronous);
    } else {
        static_assert(std::is_integral_v<Init> && sizeof(Init) <= 4,
                      "scan requires an integer initial value of at most 32 bits");
        return detail::scan(temporary_storage, storage_size, input, output, size,
                            static_cast<unsigned>(initial_value), false, stream, debug_synchronous);
    }
}
} // namespace rocprim
