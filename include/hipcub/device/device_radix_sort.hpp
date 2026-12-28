#pragma once

#include <rocprim/device/device_radix_sort.hpp>

namespace hipcub {
struct DeviceRadixSort {
    template<class Key, class Size>
    static hipError_t SortKeys(void* temp, size_t& bytes, const Key* input, Key* output,
                               Size count, int beginBit = 0, int endBit = sizeof(Key) * 8,
                               hipStream_t stream = nullptr) {
        if (count < 0 || beginBit < 0 || endBit < beginBit) return hipErrorInvalidValue;
        return rocprim::radix_sort_keys(temp, bytes, input, output, count, beginBit, endBit, stream);
    }

    template<class Key, class Value, class Size>
    static hipError_t SortPairs(void* temp, size_t& bytes, const Key* keysIn, Key* keysOut,
                                const Value* valuesIn, Value* valuesOut, Size count,
                                int beginBit = 0, int endBit = sizeof(Key) * 8,
                                hipStream_t stream = nullptr) {
        if (count < 0 || beginBit < 0 || endBit < beginBit) return hipErrorInvalidValue;
        return rocprim::radix_sort_pairs(temp, bytes, keysIn, keysOut, valuesIn, valuesOut,
                                         count, beginBit, endBit, stream);
    }

    template<class Key, class Size>
    static hipError_t SortKeysDescending(void* temp, size_t& bytes, const Key* input, Key* output,
                               Size count, int beginBit = 0, int endBit = sizeof(Key) * 8,
                               hipStream_t stream = nullptr) {
        if (count < 0 || beginBit < 0 || endBit < beginBit) return hipErrorInvalidValue;
        return rocprim::radix_sort_keys_desc(temp, bytes, input, output, count, beginBit, endBit, stream);
    }

    template<class Key, class Value, class Size>
    static hipError_t SortPairsDescending(void* temp, size_t& bytes, const Key* keysIn, Key* keysOut,
                                const Value* valuesIn, Value* valuesOut, Size count,
                                int beginBit = 0, int endBit = sizeof(Key) * 8,
                                hipStream_t stream = nullptr) {
        if (count < 0 || beginBit < 0 || endBit < beginBit) return hipErrorInvalidValue;
        return rocprim::radix_sort_pairs_desc(temp, bytes, keysIn, keysOut, valuesIn, valuesOut,
                                         count, beginBit, endBit, stream);
    }
};
} // namespace hipcub
