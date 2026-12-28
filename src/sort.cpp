// Narrow C ABI for mapped and PyTorch clients. The public rocPRIM API
// remains templated. Payloads move as opaque 32-bit words.
#include <rocprim/device/device_radix_sort.hpp>
#include <cstdint>

namespace {
template<class T>
hipError_t sort(void* scratch, size_t& bytes, const void* input, void* output,
                const unsigned* values, unsigned* result, size_t size, bool descending,
                unsigned begin, unsigned end, hipStream_t stream) {
    auto* src = static_cast<const T*>(input);
    auto* dst = static_cast<T*>(output);
    if (descending)
        return rocprim::radix_sort_pairs_desc(scratch, bytes, src, dst, values, result, size,
                                              begin, end, stream);
    return rocprim::radix_sort_pairs(scratch, bytes, src, dst, values, result, size,
                                     begin, end, stream);
}
} // namespace

extern "C" hipError_t auroraSortPairs(void* scratch, size_t* bytes, const void* input, void* output,
    const unsigned* values, unsigned* result, size_t size, int kind, int descending,
    unsigned begin, unsigned end, hipStream_t stream) {
    if (!bytes) return hipErrorInvalidValue;
    using Sort = decltype(&sort<int>);
    const Sort ops[] = {sort<int>, sort<unsigned>, sort<float>};
    if (kind < 0 || kind > 2) return hipErrorInvalidValue;
    return ops[kind](scratch, *bytes, input, output, values, result, size, descending != 0,
                     begin, end, stream);
}
