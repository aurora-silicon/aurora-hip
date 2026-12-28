#pragma once

#include <rocprim/device/device_run_length_encode.hpp>

namespace hipcub {
struct DeviceRunLengthEncode {
    template<class Input, class Unique, class Lengths, class Runs>
    static hipError_t Encode(void* temp, size_t& bytes, Input input, Unique keys,
                             Lengths lengths, Runs runs, int count, hipStream_t stream = nullptr) {
        if (count < 0) return hipErrorInvalidValue;
        return rocprim::run_length_encode(temp, bytes, input, unsigned(count), keys, lengths,
                                          runs, stream);
    }
};
} // namespace hipcub
