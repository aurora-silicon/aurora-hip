// Python clients use one ABI for int32, uint32 and binary32 scans. Equality
// of the 32-bit key representations is independent of signedness.
#include <rocprim/device/device_scan_by_key.hpp>
#include <rocprim/device/device_reduce_by_key.hpp>

namespace {
template<class T>
hipError_t run(void* scratch, size_t& bytes, const unsigned* keys, const void* input,
               void* output, size_t count, const void* init, hipStream_t stream) {
    auto* src = static_cast<const T*>(input);
    auto* dst = static_cast<T*>(output);
    if (init)
        return rocprim::exclusive_scan_by_key(scratch, bytes, keys, src, dst,
            *static_cast<const T*>(init), count, rocprim::plus<T>{}, rocprim::equal_to<unsigned>{}, stream);
    return rocprim::inclusive_scan_by_key(scratch, bytes, keys, src, dst, count,
        rocprim::plus<T>{}, rocprim::equal_to<unsigned>{}, stream);
}
} // namespace

extern "C" hipError_t auroraScanByKey(void* scratch, size_t* bytes, const unsigned* keys,
    const void* input, void* output, size_t count, int kind, const void* init, hipStream_t stream) {
    using Scan = decltype(&run<int>);
    const Scan ops[] = {run<int>, run<unsigned>, run<float>};
    if (!bytes || kind < 0 || kind > 2) return hipErrorInvalidValue;
    return ops[kind](scratch, *bytes, keys, input, output, count, init, stream);
}

extern "C" hipError_t auroraReduceByKey(void* scratch, size_t* bytes, const void* keys,
    const void* input, void* unique, void* sums, unsigned* runs, size_t count, int kind,
    hipStream_t stream) {
    if (!bytes || kind < 0 || kind > 2) return hipErrorInvalidValue;
    return rocprim::detail::reduceKeys(scratch, *bytes, keys, input, count, unique, sums,
                                       runs, sizeof(*runs), kind == 2, stream, false);
}
