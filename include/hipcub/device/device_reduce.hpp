#pragma once

#include <hipcub/device/device_scan.hpp>
#include <rocprim/device/device_reduce_by_key.hpp>

namespace hipcub {
struct DeviceReduce {
    template<class Keys, class Unique, class Input, class Output, class Count, class Size>
    static hipError_t ReduceByKey(void* temp, size_t& bytes, Keys keys, Unique unique,
                                  Input input, Output output, Count runs, Sum op, Size count,
                                  hipStream_t stream = nullptr) {
        if (count < 0) return hipErrorInvalidValue;
        return rocprim::reduce_by_key(temp, bytes, keys, input, count, unique, output, runs,
                                      op, Equality{}, stream);
    }
};
} // namespace hipcub
