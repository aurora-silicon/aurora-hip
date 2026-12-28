#pragma once

#include <rocprim/device/device_scan.hpp>
#include <type_traits>

namespace hipcub {
struct DeviceScan {
    template<class Input, class Output, class Size,
             std::enable_if_t<std::is_pointer_v<Output> && std::is_integral_v<Size>, int> = 0>
    static hipError_t InclusiveSum(void* temp, size_t& bytes, Input input, Output output,
                                   Size count, hipStream_t stream = nullptr) {
        if (count < 0) return hipErrorInvalidValue;
        return rocprim::inclusive_scan(temp, bytes, input, output, count, rocprim::plus<>{}, stream);
    }

    template<class Input, class Output, class Size,
             std::enable_if_t<std::is_pointer_v<Output> && std::is_integral_v<Size>, int> = 0>
    static hipError_t ExclusiveSum(void* temp, size_t& bytes, Input input, Output output,
                                   Size count, hipStream_t stream = nullptr) {
        if (count < 0) return hipErrorInvalidValue;
        return rocprim::exclusive_scan(temp, bytes, input, output, 0, count, rocprim::plus<>{}, stream);
    }

    template<class Data, class Size, std::enable_if_t<std::is_integral_v<Size>, int> = 0>
    static hipError_t InclusiveSum(void* temp, size_t& bytes, Data data, Size count,
                                   hipStream_t stream = nullptr) {
        return InclusiveSum(temp, bytes, data, data, count, stream);
    }

    template<class Data, class Size, std::enable_if_t<std::is_integral_v<Size>, int> = 0>
    static hipError_t ExclusiveSum(void* temp, size_t& bytes, Data data, Size count,
                                   hipStream_t stream = nullptr) {
        return ExclusiveSum(temp, bytes, data, data, count, stream);
    }
};
} // namespace hipcub
