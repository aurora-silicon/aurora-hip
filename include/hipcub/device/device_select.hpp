#pragma once

#include <rocprim/device/device_select.hpp>

namespace hipcub {
struct DeviceSelect {
    template<class Input, class Flags, class Output, class Selected>
    static hipError_t Flagged(void* temp, size_t& bytes, Input input, Flags flags,
                              Output output, Selected selected, int64_t count,
                              hipStream_t stream = nullptr) {
        if (count < 0) return hipErrorInvalidValue;
        return rocprim::select(temp, bytes, input, flags, output, selected, count, stream);
    }

    template<class Input, class Output, class Selected>
    static hipError_t Unique(void* temp, size_t& bytes, Input input, Output output,
                             Selected selected, int64_t count, hipStream_t stream = nullptr) {
        if (count < 0) return hipErrorInvalidValue;
        return rocprim::unique(temp, bytes, input, output, selected, count, rocprim::equal_to<>{}, stream);
    }
};
} // namespace hipcub
