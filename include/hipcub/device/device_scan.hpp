#pragma once

#include <rocprim/device/device_scan.hpp>
#include <rocprim/device/device_scan_by_key.hpp>
#include <type_traits>

namespace hipcub {
using Equality = rocprim::equal_to<>;
using Sum = rocprim::plus<>;

struct DeviceScan {
    template<class Keys, class Input, class Output, class Size>
    static hipError_t InclusiveScanByKey(void* temp, size_t& bytes, Keys keys, Input input,
                                        Output output, Sum op, Size count, Equality eq = {},
                                        hipStream_t stream = nullptr) {
        if (count < 0) return hipErrorInvalidValue;
        return rocprim::inclusive_scan_by_key(temp, bytes, keys, input, output, count, op, eq, stream);
    }

    template<class Keys, class Input, class Output, class Init, class Size>
    static hipError_t ExclusiveScanByKey(void* temp, size_t& bytes, Keys keys, Input input,
                                        Output output, Sum op, Init init, Size count,
                                        Equality eq = {}, hipStream_t stream = nullptr) {
        if (count < 0) return hipErrorInvalidValue;
        return rocprim::exclusive_scan_by_key(temp, bytes, keys, input, output, init, count,
                                              op, eq, stream);
    }

    template<class Keys, class Input, class Output, class Size>
    static hipError_t InclusiveSumByKey(void* temp, size_t& bytes, Keys keys, Input input,
                                       Output output, Size count, Equality eq = {},
                                       hipStream_t stream = nullptr) {
        return InclusiveScanByKey(temp, bytes, keys, input, output, Sum{}, count, eq, stream);
    }

    template<class Keys, class Input, class Output, class Size>
    static hipError_t ExclusiveSumByKey(void* temp, size_t& bytes, Keys keys, Input input,
                                       Output output, Size count, Equality eq = {},
                                       hipStream_t stream = nullptr) {
        using T = std::remove_pointer_t<Output>;
        return ExclusiveScanByKey(temp, bytes, keys, input, output, Sum{}, T{}, count, eq, stream);
    }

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
